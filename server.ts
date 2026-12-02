import express from 'express';
import { createServer as createViteServer } from 'vite';
import dotenv from 'dotenv';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import {
  GEMINI_MODEL,
  createServerGenAI,
  normalizeGeminiError,
  withGeminiRetry,
  mapReasoningMode,
  buildOpenResourceSystemInstruction,
  buildAttachmentParts,
  buildGeminiHistoryContents,
  extractGroundingFromResponse,
  FAMILY_GUIDE_RESPONSE_SCHEMA,
  type GroundingSource,
} from './src/lib/geminiServer.ts';
import crypto from 'crypto';
import {
  securityHeadersMiddleware,
  createRateLimiter,
  hashPassword,
  verifyPassword,
  signSessionToken,
  sanitizeString,
  isValidEmail,
  clampNumber,
  isAdminEmail,
} from './src/lib/security.ts';
import {
  requireAuth,
  optionalAuth,
  requireAdminOrCounsellor,
  type AuthRequest,
} from './src/middleware/auth.ts';
import {
  getOrCreateUser,
  findUserByEmail,
  upsertStudentProfileForUser,
  getStudentProfileByUserUid,
  getAllStudentProfiles,
  deleteStudentProfileById,
  recordAppVisitor,
  getAllVisitorsWithProfiles,
  logSecurityEvent,
  getRecentSecurityLogs,
} from './src/db/repository.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

app.set('trust proxy', 1);
app.use(securityHeadersMiddleware);
app.use('/api/gemini', express.json({ limit: '10mb' }));
app.use(express.json({ limit: '1mb' }));
app.use(express.static(path.resolve(__dirname, 'public')));

const authLimiter = createRateLimiter({ windowMs: 15 * 60 * 1000, max: 35, keyPrefix: 'auth' });
const visitPingLimiter = createRateLimiter({ windowMs: 60 * 1000, max: 60, keyPrefix: 'visit' });
const aiLimiter = createRateLimiter({ windowMs: 60 * 1000, max: 30, keyPrefix: 'ai' });

// Explicitly serve /logo.png with proper image/png MIME type
app.get('/logo.png', (_req, res) => {
  const logoPath = path.resolve(__dirname, 'public/logo.png');
  if (fs.existsSync(logoPath)) {
    res.setHeader('Content-Type', 'image/png');
    return res.sendFile(logoPath);
  }
  res.status(404).send('Logo not found');
});

// Helper to build Gemini tools config (live web search + optional URL context)
const buildToolsConfig = (webSearch: boolean, message: string) => {
  if (!webSearch) return undefined;
  const hasUrl = /https?:\/\/[^\s]+/i.test(message);
  return hasUrl ? [{ googleSearch: {} }, { urlContext: {} }] : [{ googleSearch: {} }];
};

// API route: Real-time Streaming Gemini 4 Hydrogen Chat (SSE + Google Search Grounding + Multimodal)
app.post('/api/gemini/chat/stream', aiLimiter, async (req, res) => {
  const sendSse = (payload: Record<string, unknown>) => {
    res.write(`data: ${JSON.stringify(payload)}\n\n`);
  };

  try {
    const {
      message,
      history = [],
      studentContext,
      language = 'en',
      webSearch = true,
      reasoningMode = 'balanced',
      attachments = [],
    } = req.body || {};

    const cleanMessage = typeof message === 'string' ? message.trim() : '';
    if (!cleanMessage && (!Array.isArray(attachments) || attachments.length === 0)) {
      return res.status(400).json({ error: 'Message or attachment is required.', code: 'BAD_REQUEST' });
    }

    const ai = createServerGenAI();
    if (!ai) {
      return res.status(503).json({
        error:
          'Gemini API key is not configured. Please check or set your GEMINI_API_KEY in the Settings > Secrets panel.',
        code: 'MISSING_API_KEY',
      });
    }

    const attachmentParts = buildAttachmentParts(attachments);
    const contents = buildGeminiHistoryContents(
      history,
      cleanMessage || 'Please analyze the attached file(s) and explain everything clearly.',
      attachmentParts
    );
    const systemInstruction = buildOpenResourceSystemInstruction(studentContext, language);
    const thinkingLevel = mapReasoningMode(reasoningMode);
    const tools = buildToolsConfig(Boolean(webSearch), cleanMessage);

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const startedAt = Date.now();
    let clientClosed = false;
    req.on('close', () => {
      clientClosed = true;
    });

    const sourceMap = new Map<string, GroundingSource>();
    const querySet = new Set<string>();

    const stream = await withGeminiRetry(() =>
      ai.models.generateContentStream({
        model: GEMINI_MODEL,
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel },
          ...(tools ? { tools } : {}),
        },
      })
    );

    let fullText = '';
    for await (const chunk of stream) {
      if (clientClosed) break;
      extractGroundingFromResponse(chunk, sourceMap, querySet);
      const delta = chunk.text || '';
      if (delta) {
        fullText += delta;
        sendSse({ type: 'chunk', text: delta });
      }
    }

    if (!clientClosed) {
      const sources = Array.from(sourceMap.values()).slice(0, 8);
      const searchQueries = Array.from(querySet.values()).slice(0, 5);
      if (sources.length > 0 || searchQueries.length > 0) {
        sendSse({ type: 'sources', sources, searchQueries });
      }
      sendSse({
        type: 'done',
        model: GEMINI_MODEL,
        reasoningMode,
        webSearch: Boolean(webSearch),
        latencyMs: Date.now() - startedAt,
        hasText: fullText.length > 0,
      });
      res.end();
    }
  } catch (error: unknown) {
    const norm = normalizeGeminiError(error);
    console.error('Error in /api/gemini/chat/stream:', error);
    if (!res.headersSent) {
      return res.status(norm.status).json({ error: norm.message, code: norm.code });
    }
    sendSse({ type: 'error', error: norm.message, code: norm.code });
    res.end();
  }
});

// API route: Standard Gemini 4 Hydrogen Chat (Non-streaming JSON)
app.post('/api/gemini/chat', aiLimiter, async (req, res) => {
  try {
    const {
      message,
      history = [],
      studentContext,
      language = 'en',
      webSearch = true,
      reasoningMode = 'balanced',
      attachments = [],
    } = req.body || {};

    const cleanMessage = typeof message === 'string' ? message.trim() : '';
    if (!cleanMessage && (!Array.isArray(attachments) || attachments.length === 0)) {
      return res.status(400).json({ error: 'Message is required.', code: 'BAD_REQUEST' });
    }

    const ai = createServerGenAI();
    if (!ai) {
      return res.status(503).json({
        error:
          'Gemini API key is not configured. Please check or set your GEMINI_API_KEY in the Settings > Secrets panel.',
        code: 'MISSING_API_KEY',
      });
    }

    const attachmentParts = buildAttachmentParts(attachments);
    const contents = buildGeminiHistoryContents(
      history,
      cleanMessage || 'Please analyze the attached file(s).',
      attachmentParts
    );
    const systemInstruction = buildOpenResourceSystemInstruction(studentContext, language);
    const thinkingLevel = mapReasoningMode(reasoningMode);
    const tools = buildToolsConfig(Boolean(webSearch), cleanMessage);

    const startedAt = Date.now();
    const response = await withGeminiRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel },
          ...(tools ? { tools } : {}),
        },
      })
    );

    const sourceMap = new Map<string, GroundingSource>();
    const querySet = new Set<string>();
    extractGroundingFromResponse(response, sourceMap, querySet);

    const reply = response.text?.trim() || '';
    if (!reply) {
      return res.status(502).json({
        error: 'Gemini returned an empty response. Please rephrase and try again.',
        code: 'UPSTREAM_ERROR',
      });
    }

    return res.json({
      reply,
      source: GEMINI_MODEL,
      sources: Array.from(sourceMap.values()).slice(0, 8),
      searchQueries: Array.from(querySet.values()).slice(0, 5),
      latencyMs: Date.now() - startedAt,
    });
  } catch (error: unknown) {
    const norm = normalizeGeminiError(error);
    console.error('Error in /api/gemini/chat:', error);
    return res.status(norm.status).json({ error: norm.message, code: norm.code });
  }
});

// API route for ASK PRISM Drawer (Open-resource Gemini 4 Hydrogen + Web Grounding + History)
app.post('/api/ask-prism', aiLimiter, async (req, res) => {
  try {
    const { message, history = [], studentContext, language = 'en', webSearch = true } = req.body || {};
    const cleanMessage = typeof message === 'string' ? message.trim() : '';
    if (!cleanMessage) {
      return res.status(400).json({ error: 'Message is required.', code: 'BAD_REQUEST' });
    }

    const ai = createServerGenAI();
    if (!ai) {
      return res.status(503).json({
        error:
          'Gemini API key is not configured. Please check or set your GEMINI_API_KEY in the Settings > Secrets panel.',
        code: 'MISSING_API_KEY',
      });
    }

    const contents = buildGeminiHistoryContents(history, cleanMessage, []);
    const systemInstruction = buildOpenResourceSystemInstruction(studentContext, language);
    const tools = buildToolsConfig(Boolean(webSearch), cleanMessage);

    const response = await withGeminiRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: mapReasoningMode('balanced') },
          ...(tools ? { tools } : {}),
        },
      })
    );

    const sourceMap = new Map<string, GroundingSource>();
    const querySet = new Set<string>();
    extractGroundingFromResponse(response, sourceMap, querySet);

    const reply = response.text?.trim() || '';
    if (!reply) {
      return res.status(502).json({
        error: 'Gemini returned an empty response. Please try again.',
        code: 'UPSTREAM_ERROR',
      });
    }

    return res.json({
      reply,
      source: GEMINI_MODEL,
      sources: Array.from(sourceMap.values()).slice(0, 6),
      searchQueries: Array.from(querySet.values()).slice(0, 4),
    });
  } catch (error: unknown) {
    const norm = normalizeGeminiError(error);
    console.error('Error in /api/ask-prism:', error);
    return res.status(norm.status).json({ error: norm.message, code: norm.code });
  }
});

// API route for Family Conversation Guide (Mediation Engine)
app.post('/api/family-guide', aiLimiter, async (req, res) => {
  try {
    const {
      studentName = 'Student',
      careerTitle = 'AI / Machine Learning Engineer',
      strainScore = 32,
      familyContext,
      language = 'en',
    } = req.body || {};
    const isTamil = language === 'ta';

    const ai = createServerGenAI();
    if (!ai) {
      return res.status(503).json({
        error:
          'Gemini API key is not configured. Please check or set your GEMINI_API_KEY in the Settings > Secrets panel.',
        code: 'MISSING_API_KEY',
      });
    }

    const langPrompt = isTamil
      ? 'Write all JSON string values in natural, respectful Tamil script (தமிழ்).'
      : 'Write all JSON string values in warm, constructive, evidence-backed English.';

    const annualBudget = Number(familyContext?.annualBudgetLakhs || 4.5);
    const prompt = `You are an expert family education mediator for Class 11-12 STEAM career decisions.
Student: ${sanitizeString(studentName, 120)}
Aspirational Career: ${sanitizeString(careerTitle, 150)}
Family Alignment Strain: ${clampNumber(strainScore, 0, 100, 32)}/100
Family Annual Budget: ₹${annualBudget} Lakhs/year (Total 4-year capacity: ₹${(annualBudget * 4).toFixed(1)} Lakhs)
Preferred Location: ${sanitizeString(familyContext?.preferredLocation || 'Flexible', 120)}
Risk Appetite: ${sanitizeString(familyContext?.riskAppetite || 'Moderate', 60)}

${langPrompt}`;

    const response = await withGeminiRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: [{ role: 'user', parts: [{ text: prompt }] }],
        config: {
          responseMimeType: 'application/json',
          responseSchema: FAMILY_GUIDE_RESPONSE_SCHEMA,
          thinkingConfig: { thinkingLevel: mapReasoningMode('fast') },
        },
      })
    );

    const rawJson = (response.text || '').trim();
    const parsed = JSON.parse(rawJson);
    return res.json({ data: parsed, source: GEMINI_MODEL });
  } catch (error: unknown) {
    const norm = normalizeGeminiError(error);
    console.error('Error in /api/family-guide:', error);
    return res.status(norm.status).json({ error: norm.message, code: norm.code });
  }
});

// =========================================================================
// AUTHENTICATION & SECURITY ROUTES
// =========================================================================

// Sync verified Firebase Google user into PostgreSQL
app.post('/api/auth/session', authLimiter, requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!req.user) {
      return res.status(401).json({ error: 'Unauthorized' });
    }
    const requestedRole = sanitizeString(req.body?.role, 20);
    const allowedRole = ['student', 'parent', 'counsellor'].includes(requestedRole) ? requestedRole : req.user.role;

    const synced = await getOrCreateUser({
      uid: req.user.uid,
      email: req.user.email,
      name: req.user.name,
      role: req.user.isAdmin ? 'counsellor' : allowedRole,
      authProvider: req.user.authProvider,
    });

    await logSecurityEvent({
      userUid: synced.uid,
      actorEmail: synced.email,
      eventType: 'AUTH_SESSION_VERIFIED',
      severity: 'info',
      detail: `Authenticated via ${req.user.authProvider} (${synced.isAdmin ? 'Admin' : synced.role})`,
    });

    res.json({
      user: {
        id: synced.uid,
        name: synced.name,
        email: synced.email,
        role: synced.role,
        isAdmin: synced.isAdmin,
        authProvider: synced.authProvider,
        mobile: synced.mobile || undefined,
      },
    });
  } catch (error: any) {
    console.error('Error in /api/auth/session:', error);
    res.status(500).json({ error: error.message || 'Failed to verify session' });
  }
});

// Register new Email/Password user with scrypt password hashing
app.post('/api/auth/register', authLimiter, async (req, res) => {
  try {
    const name = sanitizeString(req.body?.name, 120);
    const email = sanitizeString(req.body?.email, 254).toLowerCase();
    const mobile = sanitizeString(req.body?.mobile, 30);
    const password = typeof req.body?.password === 'string' ? req.body.password : '';
    const requestedRole = sanitizeString(req.body?.role, 20);

    if (!name || !email || !password) {
      return res.status(400).json({ error: 'Name, email, and password are required.' });
    }
    if (!isValidEmail(email)) {
      return res.status(400).json({ error: 'Please provide a valid email address.' });
    }
    if (password.length < 6 || password.length > 128) {
      return res.status(400).json({ error: 'Password must be between 6 and 128 characters.' });
    }

    // Prevent password-signup hijacking of designated admin email
    if (isAdminEmail(email)) {
      return res.status(403).json({
        error: 'This administrator email must sign in securely using Google Sign-In.',
      });
    }

    const existing = await findUserByEmail(email);
    if (existing) {
      return res.status(409).json({ error: 'An account with this email already exists. Please log in.' });
    }

    const safeRole = ['student', 'parent', 'counsellor'].includes(requestedRole) ? requestedRole : 'student';
    const uid = `pw-${crypto.randomUUID()}`;
    const passwordHash = hashPassword(password);

    const created = await getOrCreateUser({
      uid,
      email,
      name,
      mobile: mobile || null,
      role: safeRole,
      authProvider: 'password',
      passwordHash,
    });

    const token = signSessionToken({
      uid: created.uid,
      email: created.email,
      name: created.name,
      role: created.role,
    });

    await logSecurityEvent({
      userUid: created.uid,
      actorEmail: created.email,
      eventType: 'AUTH_PASSWORD_REGISTER',
      severity: 'info',
      detail: `New ${safeRole} account registered with scrypt credential protection`,
    });

    res.status(201).json({
      token,
      user: {
        id: created.uid,
        name: created.name,
        email: created.email,
        role: created.role,
        isAdmin: created.isAdmin,
        authProvider: 'password',
        mobile: created.mobile || undefined,
      },
    });
  } catch (error: any) {
    console.error('Error in /api/auth/register:', error);
    res.status(500).json({ error: error.message || 'Registration failed.' });
  }
});

// Login with Email & Password (verified against scrypt hash in PostgreSQL)
app.post('/api/auth/login', authLimiter, async (req, res) => {
  try {
    const email = sanitizeString(req.body?.email, 254).toLowerCase();
    const password = typeof req.body?.password === 'string' ? req.body.password : '';

    if (!email || !password) {
      return res.status(400).json({ error: 'Email and password are required.' });
    }
    if (!isValidEmail(email)) {
      return res.status(400).json({ error: 'Please enter a valid email address.' });
    }

    const user = await findUserByEmail(email);
    if (!user || !user.passwordHash) {
      await logSecurityEvent({
        actorEmail: email,
        eventType: 'AUTH_FAILED',
        severity: 'warning',
        detail: 'Failed login attempt (invalid email or Google-only account)',
      });
      return res.status(401).json({
        error: 'Invalid email or password. If you signed up with Google, please use Continue with Google.',
      });
    }

    const valid = verifyPassword(password, user.passwordHash);
    if (!valid) {
      await logSecurityEvent({
        userUid: user.uid,
        actorEmail: user.email,
        eventType: 'AUTH_FAILED',
        severity: 'warning',
        detail: 'Invalid password attempt',
      });
      return res.status(401).json({ error: 'Incorrect email or password.' });
    }

    const token = signSessionToken({
      uid: user.uid,
      email: user.email,
      name: user.name,
      role: user.role,
    });

    await logSecurityEvent({
      userUid: user.uid,
      actorEmail: user.email,
      eventType: 'AUTH_PASSWORD_LOGIN',
      severity: 'info',
      detail: `Password sign-in succeeded (${user.role})`,
    });

    res.json({
      token,
      user: {
        id: user.uid,
        name: user.name,
        email: user.email,
        role: user.role,
        isAdmin: user.isAdmin,
        authProvider: user.authProvider,
        mobile: user.mobile || undefined,
      },
    });
  } catch (error: any) {
    console.error('Error in /api/auth/login:', error);
    res.status(500).json({ error: error.message || 'Authentication failed.' });
  }
});

app.get('/api/auth/me', requireAuth, (req: AuthRequest, res) => {
  res.json({ user: req.user });
});

// =========================================================================
// VISITOR TRACKING & STUDENT PROFILE PERSISTENCE ROUTES
// =========================================================================

// Record app visit (works on landing/guest visit and upgrades seamlessly when authenticated)
app.post('/api/visits/ping', visitPingLimiter, optionalAuth, async (req: AuthRequest, res) => {
  try {
    const visitorSessionId = sanitizeString(req.body?.visitorSessionId, 120);
    if (!visitorSessionId) {
      return res.status(400).json({ error: 'visitorSessionId is required' });
    }

    const ua = sanitizeString(req.headers['user-agent'] || '', 200);
    const isMobile = /mobile|android|iphone|ipad/i.test(ua);
    const deviceType = sanitizeString(req.body?.deviceType, 40) || (isMobile ? 'Mobile' : 'Desktop');
    const browserSummary =
      sanitizeString(req.body?.browserSummary, 100) ||
      (ua.includes('Chrome') ? 'Chrome' : ua.includes('Firefox') ? 'Firefox' : ua.includes('Safari') ? 'Safari' : 'Web Browser');
    const pageVisited = sanitizeString(req.body?.pageVisited, 80) || '/';

    let linkedProfileId: number | null = null;
    if (req.user) {
      const existingProfile = await getStudentProfileByUserUid(req.user.uid);
      if (existingProfile) linkedProfileId = existingProfile.id;
    }

    const visitor = await recordAppVisitor({
      visitorSessionId,
      userUid: req.user?.uid || null,
      studentProfileId: linkedProfileId,
      visitorName: req.user?.name || sanitizeString(req.body?.visitorName, 120) || 'Guest Visitor',
      visitorEmail: req.user?.email || null,
      role: req.user?.role || sanitizeString(req.body?.role, 20) || 'student',
      deviceType,
      browserSummary,
      pageVisited,
    });

    res.json({ ok: true, visitId: visitor.id, visitCount: visitor.visitCount });
  } catch (error: any) {
    console.error('Error in /api/visits/ping:', error);
    res.status(500).json({ error: 'Unable to record visit' });
  }
});

// Get the authenticated user's own stored student profile
app.get('/api/profiles/me', requireAuth, async (req: AuthRequest, res) => {
  try {
    const profile = await getStudentProfileByUserUid(req.user!.uid);
    res.json({ profile });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to fetch profile' });
  }
});

// Save or update the authenticated student's profile in Cloud SQL
app.post('/api/profiles', requireAuth, async (req: AuthRequest, res) => {
  try {
    const user = req.user!;
    const body = req.body || {};

    const name = sanitizeString(body.name, 120) || user.name;
    const email = sanitizeString(body.email, 254).toLowerCase() || user.email;
    if (!isValidEmail(email)) {
      return res.status(400).json({ error: 'Valid student email is required.' });
    }

    const age = clampNumber(body.age, 12, 40, 18);
    const academicScore = clampNumber(body.academicScore, 0, 100, 85);
    const prismScore = Math.round(clampNumber(body.prismScore, 0, 100, 88));
    const studentFit = Math.round(clampNumber(body.studentFit, 0, 100, 90));
    const financialFit = Math.round(clampNumber(body.financialFit, 0, 100, 85));
    const conflictIndex = Math.round(clampNumber(body.conflictIndex, 0, 100, 24));

    const allowedStatus = ['Stable', 'High Conflict', 'Financial Risk', 'Needs Review'];
    const rawStatus = sanitizeString(body.status, 30);
    const status = allowedStatus.includes(rawStatus)
      ? rawStatus
      : conflictIndex > 50
      ? 'High Conflict'
      : financialFit < 60
      ? 'Financial Risk'
      : 'Stable';

    const saved = await upsertStudentProfileForUser({
      userUid: user.uid,
      createdByUid: user.uid,
      name,
      email,
      mobile: sanitizeString(body.mobile, 30) || null,
      age,
      location: sanitizeString(body.location, 150) || 'Chennai, Tamil Nadu',
      educationLevel: sanitizeString(body.educationLevel, 50) || 'grade12',
      classDegree: sanitizeString(body.classDegree, 150) || 'Grade 12',
      academicStream: sanitizeString(body.academicStream, 150) || 'Science — PCM + Computer Science',
      schoolOrCollege: sanitizeString(body.schoolOrCollege, 200),
      academicScore,
      skillsJson: typeof body.skills === 'object' && body.skills ? body.skills : {},
      interestsJson: Array.isArray(body.interests) ? body.interests.slice(0, 20).map((s: any) => sanitizeString(s, 80)) : [],
      cognitivePreferencesJson:
        typeof body.cognitivePreferences === 'object' && body.cognitivePreferences ? body.cognitivePreferences : {},
      swotJson: typeof body.swot === 'object' && body.swot ? body.swot : {},
      familyProfileJson: typeof body.familyProfile === 'object' && body.familyProfile ? body.familyProfile : {},
      topCareer: sanitizeString(body.topCareer, 150) || 'AI / Machine Learning Engineer',
      prismScore,
      studentFit,
      financialFit,
      conflictIndex,
      status,
      notes: sanitizeString(body.notes, 500),
    });

    // Link visitor session if provided
    const visitorSessionId = sanitizeString(body.visitorSessionId, 120);
    if (visitorSessionId) {
      await recordAppVisitor({
        visitorSessionId,
        userUid: user.uid,
        studentProfileId: saved.id,
        visitorName: saved.name,
        visitorEmail: saved.email,
        role: user.role,
        deviceType: sanitizeString(body.deviceType, 40) || 'Desktop',
        browserSummary: sanitizeString(body.browserSummary, 100) || 'Web Browser',
        pageVisited: 'profile-saved',
      });
    }

    await logSecurityEvent({
      userUid: user.uid,
      actorEmail: user.email,
      eventType: 'PROFILE_SAVED',
      severity: 'info',
      detail: `Student profile (${saved.profileCode}) saved for ${saved.name}`,
    });

    res.json({ profile: saved });
  } catch (error: any) {
    console.error('Error in POST /api/profiles:', error);
    res.status(500).json({ error: error.message || 'Failed to save student profile.' });
  }
});

// =========================================================================
// ADMIN / COUNSELLOR DIRECTORY ROUTES (Protected by Role & Admin Verification)
// =========================================================================

// View ALL student profiles stored in Cloud SQL
app.get('/api/admin/students', requireAuth, requireAdminOrCounsellor, async (req: AuthRequest, res) => {
  try {
    const profiles = await getAllStudentProfiles();
    await logSecurityEvent({
      userUid: req.user!.uid,
      actorEmail: req.user!.email,
      eventType: 'ADMIN_STUDENTS_VIEWED',
      severity: 'info',
      detail: `Viewed ${profiles.length} student profiles in database directory`,
    });
    res.json({ students: profiles });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to fetch student directory.' });
  }
});

// Add a new student profile directly into Cloud SQL (Admin / Counsellor)
app.post('/api/admin/students', requireAuth, requireAdminOrCounsellor, async (req: AuthRequest, res) => {
  try {
    const body = req.body || {};
    const name = sanitizeString(body.name, 120);
    const email = sanitizeString(body.email, 254).toLowerCase();

    if (!name || !email || !isValidEmail(email)) {
      return res.status(400).json({ error: 'Valid student full name and email are required.' });
    }

    const age = clampNumber(body.age, 12, 40, 18);
    const academicScore = clampNumber(body.academicScore, 0, 100, 85);
    const prismScore = Math.round(clampNumber(body.prismScore, 0, 100, 88));
    const studentFit = Math.round(clampNumber(body.studentFit, 0, 100, 90));
    const financialFit = Math.round(clampNumber(body.financialFit, 0, 100, 85));
    const conflictIndex = Math.round(clampNumber(body.conflictIndex, 0, 100, 22));
    const allowedStatus = ['Stable', 'High Conflict', 'Financial Risk', 'Needs Review'];
    const rawStatus = sanitizeString(body.status, 30);
    const status = allowedStatus.includes(rawStatus)
      ? rawStatus
      : conflictIndex > 50
      ? 'High Conflict'
      : financialFit < 60
      ? 'Financial Risk'
      : 'Stable';

    const created = await upsertStudentProfileForUser({
      userUid: null, // Manually added profile (not bound to admin's personal UID)
      createdByUid: req.user!.uid,
      name,
      email,
      mobile: sanitizeString(body.mobile, 30) || null,
      age,
      location: sanitizeString(body.location, 150) || 'Chennai, Tamil Nadu',
      educationLevel: sanitizeString(body.educationLevel, 50) || 'grade12',
      classDegree: sanitizeString(body.classDegree, 150) || 'Grade 12 (PCM + CS)',
      academicStream: sanitizeString(body.academicStream, 150) || 'Science — PCM + Computer Science',
      schoolOrCollege: sanitizeString(body.schoolOrCollege, 200),
      academicScore,
      skillsJson: typeof body.skills === 'object' && body.skills ? body.skills : { technical: 85, mathLogic: 88, problemSolving: 86, communication: 80, analyticalThinking: 87 },
      interestsJson: Array.isArray(body.interests) ? body.interests.slice(0, 20).map((s: any) => sanitizeString(s, 80)) : [],
      cognitivePreferencesJson:
        typeof body.cognitivePreferences === 'object' && body.cognitivePreferences ? body.cognitivePreferences : {},
      swotJson: typeof body.swot === 'object' && body.swot ? body.swot : {},
      familyProfileJson: typeof body.familyProfile === 'object' && body.familyProfile ? body.familyProfile : {},
      topCareer: sanitizeString(body.topCareer, 150) || 'AI / Machine Learning Engineer',
      prismScore,
      studentFit,
      financialFit,
      conflictIndex,
      status,
      notes: sanitizeString(body.notes, 500),
    });

    await logSecurityEvent({
      userUid: req.user!.uid,
      actorEmail: req.user!.email,
      eventType: 'ADMIN_PROFILE_ADDED',
      severity: 'info',
      detail: `Added student profile ${created.name} (${created.profileCode}) to database`,
    });

    res.status(201).json({ student: created });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to add student profile.' });
  }
});

// Delete a student profile from Cloud SQL (Admin / Counsellor)
app.delete('/api/admin/students/:id', requireAuth, requireAdminOrCounsellor, async (req: AuthRequest, res) => {
  try {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      return res.status(400).json({ error: 'Invalid profile ID.' });
    }
    const deleted = await deleteStudentProfileById(id);
    if (!deleted) {
      return res.status(404).json({ error: 'Student profile not found.' });
    }
    await logSecurityEvent({
      userUid: req.user!.uid,
      actorEmail: req.user!.email,
      eventType: 'ADMIN_PROFILE_DELETED',
      severity: 'warning',
      detail: `Deleted student profile #${id} (${deleted.name})`,
    });
    res.json({ ok: true, deletedId: id });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to delete student profile.' });
  }
});

// View ALL visitors who visited the app + their linked student profile details
app.get('/api/admin/visitors', requireAuth, requireAdminOrCounsellor, async (req: AuthRequest, res) => {
  try {
    const visitors = await getAllVisitorsWithProfiles();
    res.json({ visitors });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to fetch visitors.' });
  }
});

// View recent security audit events
app.get('/api/admin/audit-logs', requireAuth, requireAdminOrCounsellor, async (_req: AuthRequest, res) => {
  try {
    const logs = await getRecentSecurityLogs(50);
    res.json({ logs });
  } catch (error: any) {
    res.status(500).json({ error: error.message || 'Failed to load audit logs.' });
  }
});

// Health check endpoint for Cloud Run
app.get('/health', (_req, res) => {
  res.status(200).send('OK');
});

// Mount Vite middleware in dev; serve built dist in production with safe fallback
async function startServer() {
  const isProduction = process.env.NODE_ENV === 'production';
  const distPath = path.resolve(__dirname, 'dist');
  const distIndexPath = path.join(distPath, 'index.html');
  const hasDist = fs.existsSync(distPath) && fs.existsSync(distIndexPath);

  if (isProduction && hasDist) {
    app.use(express.static(distPath));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/')) {
        return next();
      }
      if (fs.existsSync(distIndexPath)) {
        return res.sendFile(distIndexPath);
      }
      return res.status(404).send('Application bundle not found.');
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const port = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`PRISM ENGINE running at http://0.0.0.0:${port}`);
  });
}

startServer();
