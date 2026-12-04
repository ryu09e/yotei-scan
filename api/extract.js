'use strict';

/**
 * 予定スキャン — Vercel serverless function for POST /api/extract.
 *
 * Same behavior as server.js (standalone Node version): proxies to the
 * Gemini API using the GEMINI_API_KEY environment variable.
 * Static files are served by Vercel from public/.
 */

const GEMINI_MODEL = 'gemini-3.5-flash-lite';
const GEMINI_URL =
  'https://generativelanguage.googleapis.com/v1beta/models/' +
  GEMINI_MODEL +
  ':generateContent';

module.exports.config = {
  api: {
    bodyParser: {
      sizeLimit: '4.5mb',
    },
  },
  maxDuration: 60,
};

function buildSystemPrompt(today) {
  return [
    'あなたは、チラシ・案内文・スクリーンショットなどから予定（イベント）を抽出する専門のアシスタントです。',
    '入力に含まれる予定をすべて抽出し、指定されたJSON形式だけで回答してください。説明文やコードフェンスは付けないでください。',
    '',
    '今日の日付は ' + today + ' です。相対的な日付表現の解決にはこの日付を基準にしてください。',
    '',
    '出力形式: 次のフィールドを持つオブジェクトのJSON配列。',
    '[{"title": string, "date": "YYYY-MM-DD", "startTime": "HH:MM" または null, "endTime": "HH:MM" または null, "allDay": boolean, "location": string, "memo": string}]',
    '',
    '抽出ルール:',
    '1. 入力に含まれる予定は、複数あってもすべて抽出すること。1件もなければ空配列 [] を返すこと。',
    '2. 年が書かれていない場合は、その日付が今日以降になる最も近い未来の年を選ぶこと。',
    '3. 「今日」「明日」「明後日」「来週の月曜」のような相対的な日付は、今日の日付を基準に具体的な日付（YYYY-MM-DD）に変換すること。',
    '4. 時刻が書かれていない予定は allDay=true とし、startTime と endTime は null にすること。',
    '5. 開始時刻だけが書かれている場合は、endTime は開始時刻の1時間後にすること。',
    '6. 「開場 17:00 / 開演 18:00」のような場合は、開始時刻は開演時刻（18:00）とし、開場時刻は memo に書くこと。',
    '7. 「10:00開始（9:45集合）」のような場合は、集合時刻を優先し、開始時刻は集合時刻（9:45）とすること。もとの開始時刻は memo に書くこと。',
    '8. 締切・期限を表す予定（「〜まで」「申込締切」「提出期限」など）は、title の先頭に「**」を付けること。',
    '9. title は要点だけに短くまとめ、日本語で15〜20文字程度にすること。',
    '10. 持ち物・服装・参加費・雨天時の条件・ZoomのURLやパスコードなどの詳細は、memo に箇条書き（各行の先頭に「・」）で整理して書くこと。',
    '11. location は会場名や住所など開催場所の文字列。オンライン開催の場合はその旨（例: Zoom）が分かるようにし、不明なら空文字列にすること。',
    '12. 時刻は24時間表記 HH:MM で書くこと。',
  ].join('\n');
}

function normalizeEvent(raw) {
  const e = raw && typeof raw === 'object' ? raw : {};
  const str = (v) => (typeof v === 'string' ? v : v == null ? '' : String(v));
  const timeOrNull = (v) =>
    typeof v === 'string' && /^\d{1,2}:\d{2}$/.test(v.trim()) ? v.trim() : null;
  return {
    title: str(e.title),
    date: str(e.date),
    startTime: timeOrNull(e.startTime),
    endTime: timeOrNull(e.endTime),
    allDay: Boolean(e.allDay),
    location: str(e.location),
    memo: str(e.memo),
  };
}

async function callGemini(apiKey, { text, imageBase64, imageMime, today }) {
  const parts = [];
  if (imageBase64) {
    parts.push({
      inline_data: {
        mime_type: imageMime || 'image/jpeg',
        data: imageBase64,
      },
    });
  }
  if (text) {
    parts.push({
      text: '次の文章から予定を抽出してください。\n\n' + text,
    });
  } else if (imageBase64) {
    parts.push({
      text: '添付した画像（チラシや案内、スクリーンショット）から予定を抽出してください。',
    });
  }

  const payload = {
    systemInstruction: {
      parts: [{ text: buildSystemPrompt(today) }],
    },
    contents: [{ role: 'user', parts }],
    generationConfig: {
      responseMimeType: 'application/json',
      temperature: 0.1,
    },
  };

  // Retry on temporary overload (HTTP 503 / 429): these spikes usually
  // clear within seconds, so a few attempts with backoff smooth them out.
  const MAX_ATTEMPTS = 3;
  let resp = null;
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15 * 1000);
    try {
      resp = await fetch(GEMINI_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
    } catch (e) {
      if (e && e.name === 'AbortError') {
        const err = new Error(
          'AIの応答がタイムアウトしました。時間をおいて再度お試しください。'
        );
        err.status = 504;
        throw err;
      }
      const err = new Error(
        'AIサービスに接続できませんでした。ネットワークを確認して再度お試しください。'
      );
      err.status = 502;
      throw err;
    } finally {
      clearTimeout(timer);
    }
    if (
      resp &&
      (resp.status === 503 || resp.status === 429) &&
      attempt < MAX_ATTEMPTS
    ) {
      await new Promise((r) => setTimeout(r, attempt === 1 ? 3000 : 8000));
      continue;
    }
    break;
  }

  const data = await resp.json().catch(() => null);
  if (!resp.ok) {
    const detail =
      data && data.error && data.error.message ? data.error.message : '';
    const err = new Error(
      'Gemini APIでエラーが発生しました（HTTP ' + resp.status + '）' +
        (detail ? ': ' + detail : '')
    );
    err.status = 502;
    throw err;
  }

  const partsOut =
    data &&
    data.candidates &&
    data.candidates[0] &&
    data.candidates[0].content &&
    Array.isArray(data.candidates[0].content.parts)
      ? data.candidates[0].content.parts
      : [];
  const textOut = partsOut.map((p) => (p && p.text) || '').join('').trim();

  let parsed;
  try {
    parsed = JSON.parse(textOut);
  } catch (_) {
    const cleaned = textOut.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
    parsed = JSON.parse(cleaned);
  }
  const arr = Array.isArray(parsed) ? parsed : parsed && parsed.events;
  if (!Array.isArray(arr)) {
    const err = new Error('AIの応答を読み取れませんでした。もう一度お試しください。');
    err.status = 502;
    throw err;
  }
  return arr.map(normalizeEvent);
}

module.exports = async function handler(req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method Not Allowed' });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return res.status(500).json({
      error:
        'サーバーに Gemini API キーが設定されていません（環境変数 GEMINI_API_KEY）。管理者に連絡してください。',
    });
  }

  let body = req.body;
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch (_) {
      return res.status(400).json({ error: 'リクエストの形式が正しくありません。' });
    }
  }
  if (!body || typeof body !== 'object') body = {};

  const text = typeof body.text === 'string' ? body.text.trim() : '';
  const imageBase64 =
    typeof body.imageBase64 === 'string' && body.imageBase64.length > 0
      ? body.imageBase64.replace(/^data:[^;]+;base64,/, '')
      : '';
  const imageMime =
    typeof body.imageMime === 'string' ? body.imageMime : 'image/jpeg';
  const today =
    typeof body.today === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(body.today)
      ? body.today
      : new Date().toISOString().slice(0, 10);

  if (!text && !imageBase64) {
    return res.status(400).json({
      error: '文章か画像のどちらかを入力してください。',
    });
  }

  try {
    const events = await callGemini(apiKey, { text, imageBase64, imageMime, today });
    return res.status(200).json({ events });
  } catch (e) {
    const status = e && e.status ? e.status : 502;
    return res.status(status).json({
      error:
        (e && e.message) ||
        '読み取りに失敗しました。時間をおいて再度お試しください。',
    });
  }
}
