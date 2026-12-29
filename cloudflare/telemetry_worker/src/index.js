/**
 * SVWB-AI 可选零 PII 匿名众包遥测接收模板（Cloudflare Worker + R2）。
 *
 * - 仅接受 POST /v1/ingest，单包上限 512 KB；
 * - 严禁记录客户端 IP、Cookie 或 Authorization；
 * - 按 UTC 日期分区写入 R2 存储桶，供社区聚合高段位对局与未知卡统计。
 */

const MAX_BYTES = 512 * 1024;

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return Response.json({ ok: true, service: "svwb-ai-telemetry-worker", pii_stored: false });
    }
    if (request.method !== "POST" || url.pathname !== "/v1/ingest") {
      return Response.json({ ok: false, error: "method_or_path_not_allowed" }, { status: 405 });
    }

    const contentLength = Number(request.headers.get("content-length") || "0");
    if (contentLength > MAX_BYTES) {
      return Response.json({ ok: false, error: "payload_too_large" }, { status: 413 });
    }

    const buf = await request.arrayBuffer();
    if (buf.byteLength === 0) {
      return Response.json({ ok: false, error: "empty_payload" }, { status: 400 });
    }
    if (buf.byteLength > MAX_BYTES) {
      return Response.json({ ok: false, error: "payload_too_large" }, { status: 413 });
    }

    const encoding = (request.headers.get("content-encoding") || "").toLowerCase();
    const isGzip = encoding === "gzip";
    const now = new Date();
    const day = now.toISOString().slice(0, 10);
    const key = `telemetry/${day}/${crypto.randomUUID()}.${isGzip ? "jsonl.gz" : "jsonl"}`;

    await env.TELEMETRY_BUCKET.put(key, buf, {
      httpMetadata: {
        contentType: "application/x-ndjson",
        ...(isGzip ? { contentEncoding: "gzip" } : {}),
      },
      customMetadata: {
        schema: "svwb-ai-v1",
        pii: "none",
      },
    });

    return Response.json({ ok: true, stored_key: key, bytes: buf.byteLength }, { status: 202 });
  },
};
