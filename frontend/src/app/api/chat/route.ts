/**
 * Next.js API route — `/api/chat`
 *
 * Bridge between the Vercel AI SDK `useChat` hook (v4 / TextStreamChatTransport)
 * and the FastAPI backend.
 *
 * Flow:
 *   Browser → POST /api/chat (this route, body: { messages, student_level, thread_id })
 *           → POST http://localhost:8000/api/chat  (FastAPI, body: { message, student_level, thread_id })
 *   FastAPI SSE stream → extract `token` events → plain UTF-8 text stream
 *           → TextStreamChatTransport reassembles tokens into UIMessage parts
 */

export const dynamic = "force-dynamic";

interface SimpleMessage {
  role: string;
  content: string;
}

interface ChatBody {
  messages: SimpleMessage[];
  student_level?: string;
  thread_id: string;
  /** Optional list of preferred technologies — forwarded to FastAPI StreamChatRequest. */
  favorite_tech?: string[];
}

export async function POST(req: Request): Promise<Response> {
  let body: ChatBody;
  try {
    body = (await req.json()) as ChatBody;
  } catch {
    return new Response("Invalid JSON body", { status: 400 });
  }

  const messages = body.messages ?? [];
  const lastUser = [...messages]
    .reverse()
    .find((m) => m.role === "user");

  if (!lastUser || !lastUser.content?.trim()) {
    return new Response("No user message", { status: 400 });
  }

  const apiUrl =
    process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

  let fastapiResp: Response;
  try {
    fastapiResp = await fetch(`${apiUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8" },
      body: JSON.stringify({
        message: lastUser.content,
        student_level: body.student_level ?? "beginner",
        thread_id: body.thread_id,
        favorite_tech: body.favorite_tech ?? [],
      }),
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return new Response(
      `سرور پشتیبان در دسترس نیست: ${msg}`,
      {
        status: 503,
        headers: { "Content-Type": "text/plain; charset=utf-8" },
      }
    );
  }

  if (!fastapiResp.ok || !fastapiResp.body) {
    const text = await fastapiResp.text().catch(() => "");
    return new Response(`Backend returned ${fastapiResp.status}: ${text}`, {
      status: fastapiResp.status,
    });
  }

  // ── Transform FastAPI SSE → plain-text stream ──────────────────────────────
  // TextStreamChatTransport expects a raw text/plain stream where each chunk
  // is a plain token string.  Our FastAPI emits:
  //   data: {"type": "token", "content": "سلام"}\n\n
  // We parse and forward only the content strings.
  //
  // UTF-8 correctness:
  //   • decoder uses { stream: true } so multi-byte Persian sequences that
  //     straddle a network chunk boundary are held in the decoder's internal
  //     buffer and emitted intact on the next read — no garbled characters.
  //   • After the read loop we call decoder.decode() (no args) to flush any
  //     bytes still buffered inside the decoder (e.g. the very last chunk).
  //   • encoder.encode(string) always produces valid UTF-8 bytes.
  //   • We do NOT set Transfer-Encoding manually — Next.js / Node.js handles
  //     framing automatically; the header is invalid over HTTP/2.
  const encoder = new TextEncoder();
  const readable = new ReadableStream<Uint8Array>({
    async start(controller) {
      const reader = fastapiResp.body!.getReader();
      // { fatal: false } means invalid bytes are replaced with U+FFFD instead
      // of throwing, so a single bad chunk never kills the whole stream.
      const decoder = new TextDecoder("utf-8", { fatal: false });
      let buffer = "";

      function processBuffer() {
        const lines = buffer.split("\n");
        // Keep the last segment — it may be an incomplete line.
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const jsonStr = line.slice(6).trim();
          if (!jsonStr) continue;

          try {
            const event = JSON.parse(jsonStr) as {
              type: string;
              content?: string;
              message?: string;
            };
            if (event.type === "token" && event.content) {
              controller.enqueue(encoder.encode(event.content));
            }
            if (event.type === "error" && event.message) {
              controller.enqueue(
                encoder.encode(`\n\n⚠️ خطا: ${event.message}`)
              );
            }
          } catch {
            // skip malformed SSE lines silently
          }
        }
      }

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            // Flush the decoder's internal multi-byte buffer then drain
            // any final incomplete line still sitting in `buffer`.
            buffer += decoder.decode();
            processBuffer();
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          processBuffer();
        }
      } finally {
        controller.close();
      }
    },
  });

  return new Response(readable, {
    status: 200,
    headers: {
      // charset=utf-8 is explicit so browsers and the AI SDK parse Persian
      // token strings correctly without needing Content-Type sniffing.
      "Content-Type": "text/plain; charset=utf-8",
      // no-transform prevents proxies from re-encoding the UTF-8 body.
      "Cache-Control": "no-cache, no-transform",
      "X-Content-Type-Options": "nosniff",
    },
  });
}
