'use strict';

/**
 * 予定スキャン (standalone) — dependency-free Node.js server.
 *
 * - Serves the single-file frontend from public/
 * - POST /api/extract proxies to the Gemini API using the
 *   GEMINI_API_KEY environment variable (never hardcoded).
 */

const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
const HOST = '0.0.0.0';
const PUBLIC_DIR = path.join(__dirname, 'public');

const GEMINI_MODEL = 'gemini-2.5-flash';
const GEMINI_URL =
  'https://generativelanguage.googleapis.com/v1beta/models/' +
  GEMINI_MODEL +
  ':generateContent';

const MAX_BODY_BYTES = 20 * 1024 * 1024; // base64 images can be large

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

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

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90 * 1000);
  let resp;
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
    // Tolerate accidental code fences around the JSON.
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

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error('データが大きすぎます。画像を小さくして再度お試しください。'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

async function handleExtract(req, res) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return sendJson(res, 500, {
      error:
        'サーバーに Gemini API キーが設定されていません（環境変数 GEMINI_API_KEY）。管理者に連絡してください。',
    });
  }

  let body;
  try {
    const raw = await readBody(req);
    body = raw ? JSON.parse(raw) : {};
  } catch (e) {
    return sendJson(res, 400, {
      error: e && e.message ? e.message : 'リクエストの形式が正しくありません。',
    });
  }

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
    return sendJson(res, 400, {
      error: '文章か画像のどちらかを入力してください。',
    });
  }

  try {
    const events = await callGemini(apiKey, { text, imageBase64, imageMime, today });
    return sendJson(res, 200, { events });
  } catch (e) {
    const status = e && e.status ? e.status : 502;
    return sendJson(res, status, {
      error:
        (e && e.message) ||
        '読み取りに失敗しました。時間をおいて再度お試しください。',
    });
  }
}

function serveStatic(req, res) {
  let urlPath;
  try {
    urlPath = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  } catch (_) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Bad Request');
  }
  if (urlPath === '/') urlPath = '/index.html';

  const filePath = path.normalize(path.join(PUBLIC_DIR, urlPath));
  if (!filePath.startsWith(PUBLIC_DIR + path.sep) && filePath !== PUBLIC_DIR) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Forbidden');
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      return res.end('Not Found');
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=86400',
    });
    res.end(data);
  });
}

const server = http.createServer((req, res) => {
  if (req.method === 'POST' && req.url === '/api/extract') {
    handleExtract(req, res).catch(() => {
      if (!res.headersSent) {
        sendJson(res, 500, { error: 'サーバーでエラーが発生しました。' });
      }
    });
    return;
  }
  if (req.method === 'GET' || req.method === 'HEAD') {
    serveStatic(req, res);
    return;
  }
  res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Method Not Allowed');
});

server.listen(PORT, HOST, () => {
  console.log('yotei-scan listening on http://' + HOST + ':' + PORT);
});
