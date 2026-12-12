import dotenv from 'dotenv';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in environment secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function withRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      if (attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 400 * attempt));
      }
    }
  }
  throw lastError;
}

function extractErrorInfo(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('GEMINI_API_KEY is not configured')) {
    return { status: 500, message: raw };
  }
  if (raw.includes('403') || raw.includes('PERMISSION_DENIED') || raw.includes('API_KEY_INVALID')) {
    return {
      status: 403,
      message: 'Gemini API authentication failed. Please verify GEMINI_API_KEY in Settings > Secrets.',
    };
  }
  if (raw.includes('429') || raw.includes('RESOURCE_EXHAUSTED')) {
    return {
      status: 429,
      message: 'Gemini API rate limit or quota reached. Please try again shortly or check quota in Settings > Secrets.',
    };
  }
  return { status: 502, message: `AI analysis request failed: ${raw}` };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', timestamp: new Date().toISOString() });
  });

  app.post('/api/ai/executive-summary', async (req, res) => {
    try {
      const payload = req.body;
      if (!payload || !payload.metrics) {
        res.status(400).json({ error: 'Missing required workforce metrics payload.' });
        return;
      }

      const ai = getGeminiClient();
      const prompt = `You are a senior People Analytics advisor briefing the executive leadership team of Forge Oil and Gas in Calgary, Alberta, Canada.

Context:
- Reference Snapshot Date: 1 December 2026
- Note: Data is synthetic for demonstration purposes. Historical, Current, and Recent Exit cohorts are strictly separated.
- Active Filters: ${JSON.stringify(payload.filters)}
- Workforce KPIs: ${JSON.stringify(payload.metrics)}
- Department Breakdown: ${JSON.stringify(payload.departmentStats)}
- Top Statistical Attrition Associations (Logistic Regression): ${JSON.stringify(payload.topDrivers)}
- Recent Exit Context (Nov 2026 resignations): ${JSON.stringify(payload.recentExits)}

Instructions:
1. Summarize the current workforce situation clearly in plain executive language using exact numbers from the payload (CAD for financial figures).
2. Highlight the strongest observed patterns across overtime, workload, job satisfaction, engagement, and departmental exposure.
3. Explicitly distinguish statistical association in historical snapshots from proven causation—state clearly that correlations and model weights do not guarantee causal outcomes.
4. Recommend 3 to 4 practical, supportive retention and workload-balancing strategies tailored to oil and gas office and field operations (e.g., Calgary, Fort McMurray, Grande Prairie).
5. Keep the response concise, grounded strictly in the provided data, and free of speculation.`;

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: prompt,
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                executiveOverview: {
                  type: Type.STRING,
                  description: 'A 2-3 sentence executive synthesis of active headcount, recent exits, expected 90-day departures, and financial exposure in CAD.',
                },
                keyFindings: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: '3 to 4 concise, data-backed bullet findings referencing exact percentages, hours, scores, or departments.',
                },
                causationCaveat: {
                  type: Type.STRING,
                  description: 'A clear 1-2 sentence methodological note distinguishing observed historical association from causal proof.',
                },
                supportiveRecommendations: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      title: { type: Type.STRING },
                      rationale: { type: Type.STRING },
                      targetGroup: { type: Type.STRING },
                    },
                    required: ['title', 'rationale', 'targetGroup'],
                  },
                  description: '3 to 4 supportive, non-punitive workforce retention actions.',
                },
              },
              required: [
                'executiveOverview',
                'keyFindings',
                'causationCaveat',
                'supportiveRecommendations',
              ],
            },
          },
        }),
      );

      const text = response.text?.trim();
      if (!text) {
        throw new Error('Empty response received from Gemini.');
      }
      res.json(JSON.parse(text));
    } catch (err) {
      const info = extractErrorInfo(err);
      res.status(info.status).json({ error: info.message });
    }
  });

  app.post('/api/ai/explain-prediction', async (req, res) => {
    try {
      const payload = req.body;
      if (!payload || !payload.profile || !payload.predictions) {
        res.status(400).json({ error: 'Missing required simulation profile or predictions payload.' });
        return;
      }

      const ai = getGeminiClient();
      const prompt = `You are a People Analytics specialist at Forge Oil and Gas (Calgary, Alberta) explaining the result of a hypothetical employee attrition simulation to an HR manager or department leader.

Important Policy & Framing:
- This is a HYPOTHETICAL profile simulation for educational and workforce-planning demonstration only.
- Never frame this as a ranking of a real person or an automated/adverse employment decision.
- Explicitly distinguish model-estimated statistical risk from guaranteed individual behavior.

Hypothetical Profile:
${JSON.stringify(payload.profile)}

Model Forecast Outputs:
${JSON.stringify(payload.predictions)}

Top Local Feature Contributions (90-day model):
${JSON.stringify(payload.topContributors)}

Suggested Supportive Interventions:
${JSON.stringify(payload.interventions)}

Instructions:
Provide a clear, empathetic, plain-business-language explanation covering:
1. Overall retention outlook across the 30, 60, and 90-day horizons.
2. Which workplace conditions are pushing predicted risk up or protecting retention in this hypothetical scenario.
3. Uncertainty and model limitations (association vs. causation; probability range rather than certainty).
4. Supportive, constructive workplace adjustments management could explore.`;

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: prompt,
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                summary: {
                  type: Type.STRING,
                  description: 'Plain-business-language summary of the retention outlook for this hypothetical profile.',
                },
                driverNarrative: {
                  type: Type.STRING,
                  description: 'Clear explanation of the main workplace factors raising or lowering the estimated probability.',
                },
                uncertaintyNote: {
                  type: Type.STRING,
                  description: 'Reminder that outputs are probabilistic estimates from historical associations for hypothetical planning only.',
                },
                recommendedActions: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: '3 to 4 practical, supportive management actions tailored to this scenario.',
                },
              },
              required: ['summary', 'driverNarrative', 'uncertaintyNote', 'recommendedActions'],
            },
          },
        }),
      );

      const text = response.text?.trim();
      if (!text) {
        throw new Error('Empty response received from Gemini.');
      }
      res.json(JSON.parse(text));
    } catch (err) {
      const info = extractErrorInfo(err);
      res.status(info.status).json({ error: info.message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Forge Workforce Intelligence server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
