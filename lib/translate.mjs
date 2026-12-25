// OpenAI ⇄ Quick message rendering + model/mode mapping.
// Conversation history travels in text. The application instructions travel
// separately in Quick's per-turn custom_prompt, which the desktop backend
// actually passes to the model.

import { archiveOversizedBlock } from './archive.mjs'

/** Text content of one content-part object (OpenAI/Anthropic/Responses shapes). */
function partText(p, mapToolName) {
  if (typeof p === 'string') return p
  const t = p?.type
  if (t === 'text' || t === 'input_text' || t === 'output_text') return p.text ?? ''
  if (t === 'image_url' || t === 'input_image' || t === 'image') return '[image]'
  if (t === 'file' || t === 'input_file') return '[file omitted]'
  if (t === 'tool_result') return textOf(p.content, mapToolName) // string or nested parts
  if (t === 'tool_use') {
    const args = typeof p.input === 'string' ? p.input : JSON.stringify(p.input ?? {})
    const raw = p.name ?? 'tool'
    const name = mapToolName ? mapToolName(raw) : raw
    return `[called tool ${name}(${args})]`
  }
  return '' // thinking/redacted_thinking/audio/etc carry no user-visible text
}

/** Text content of an OpenAI message (string or parts array). */
export function textOf(content, mapToolName) {
  if (content == null) return ''
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return content.map((p) => partText(p, mapToolName)).filter(Boolean).join('\n')
  }
  return String(content)
}

const DATA_URL = /^data:(image\/[\w.+-]+);base64,(.+)$/s

/** One image part as {mimeType, data(base64)} or {url} when it isn't inline data. */
function partImage(p) {
  const t = p?.type
  if (t !== 'image_url' && t !== 'input_image' && t !== 'image') return null
  const src = p.source
  if (src?.type === 'base64' && typeof src.data === 'string') return { mimeType: src.media_type || 'image/png', data: src.data }
  const url = typeof p.image_url === 'string' ? p.image_url : p.image_url?.url ?? p.url ?? (typeof p.data === 'string' && p.mimeType ? `data:${p.mimeType};base64,${p.data}` : '')
  const m = DATA_URL.exec(String(url ?? ''))
  return m ? { mimeType: m[1], data: m[2].replace(/\s+/g, '') } : { url: String(url ?? '') }
}

/** Images in a message's content, including those nested in tool_result parts. */
export function imagesOf(content) {
  if (!Array.isArray(content)) return []
  return content.flatMap((p) => (p?.type === 'tool_result' ? imagesOf(p.content) : [partImage(p)].filter(Boolean)))
}

const IMAGE_ENTRY_OVERHEAD = 256

// Cloud-upload caps for images too big for the inline frame (per turn).
// Quick's media-proxy signing service caps images at 10 MiB (desktop paste
// caps at 20 MiB; upload-attachment itself forwards to the server).
export const MAX_UPLOAD_IMAGE_BYTES = 10 * 1024 * 1024
export const MAX_UPLOADS = 4
export const MAX_UPLOAD_TOTAL_BYTES = 20 * 1024 * 1024

const imageExt = (mimeType) => mimeType?.split('/')[1]?.replace('jpeg', 'jpg').replace(/[^a-z0-9]/gi, '') || 'img'
const decodedSize = (data) => {
  const pad = data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0
  return Math.floor((data.length * 3) / 4) - pad
}

/**
 * Pick images from `messages` for user_message.attachments. Quick counts
 * inline attachment data against the same ~64 KB frame as the text, so only
 * images whose base64 fits `maxBytes` go inline; the rest (and non-inline
 * URLs) are counted in `skipped`. With `{upload:true}` (direct/cloud
 * sessions), inline-data images that don't fit instead queue in `toUpload`
 * for lib/attach.mjs, subject to the upload caps — anything beyond them
 * still lands in `skipped`. Names are numbered across inline + upload.
 */
export function pickImages(messages, maxBytes, { upload = false } = {}) {
  const attachments = []
  const toUpload = []
  let bytes = 0
  let skipped = 0
  let seq = 0
  let uploadCount = 0
  let uploadBytes = 0
  for (const m of messages) {
    for (const img of imagesOf(m.content)) {
      const cost = (img.data?.length ?? Infinity) + IMAGE_ENTRY_OVERHEAD
      if (img.data && bytes + cost <= maxBytes) {
        attachments.push({ type: 'image', name: `image-${++seq}.${imageExt(img.mimeType)}`, size: decodedSize(img.data), mimeType: img.mimeType, data: img.data })
        bytes += cost
        continue
      }
      const decoded = img.data ? decodedSize(img.data) : Infinity
      if (upload && img.data && decoded <= MAX_UPLOAD_IMAGE_BYTES && uploadCount < MAX_UPLOADS && uploadBytes + decoded <= MAX_UPLOAD_TOTAL_BYTES) {
        toUpload.push({ mimeType: img.mimeType, data: img.data, name: `image-${++seq}.${imageExt(img.mimeType)}` })
        uploadCount++
        uploadBytes += decoded
        continue
      }
      skipped++
    }
  }
  return { attachments, bytes, skipped, toUpload }
}

/**
 * Canonical role across client dialects: some agents/gateways emit 'ai',
 * 'human', 'observation' etc. instead of the OpenAI names. Thread-reuse
 * prefix matching and transcript rendering both key off this.
 */
export function canonRole(role) {
  const r = String(role ?? '').toLowerCase()
  if (r === 'assistant' || r === 'ai' || r === 'bot' || r === 'model' || r === 'assistant_message') return 'assistant'
  if (r === 'user' || r === 'human' || r === 'input') return 'user'
  if (r === 'tool' || r === 'tool_result' || r === 'observation' || r === 'tool_output') return 'tool'
  return r
}

/** Agent modes the desktop client can send as `agent_mode`. */
export const AGENT_MODES = Object.freeze(['fast', 'balanced', 'smart', 'advanced'])

export const MODELS = Object.freeze(
  AGENT_MODES.map((mode) => ({
    id: mode,
    object: 'model',
    created: 0,
    owned_by: 'aws-quick',
    name: { fast: 'Quick Fast', balanced: 'Quick Balanced', smart: 'Quick Smart', advanced: 'Quick Advanced' }[mode],
  })),
)

/** Map a requested model id to an agent_mode; unknown → 'smart'. */
export function modeFor(model) {
  const m = String(model ?? '').trim().toLowerCase()
  const bare = m.includes('/') ? m.split('/').pop() : m
  return AGENT_MODES.includes(bare) ? bare : 'smart'
}

/** thinking_effort levels the client understands (off/low/medium/high/max). */
export const EFFORT_LEVELS = Object.freeze(['off', 'low', 'medium', 'high', 'max'])

/**
 * thinking_effort from the X-Magpie-Effort header or body.reasoning_effort.
 * Returns undefined when unset/invalid (server then uses its default).
 */
export function effortFor(effortHeader, body) {
  const raw = effortHeader ?? body?.reasoning_effort ?? body?.thinking_effort
  const v = typeof raw === 'string' ? raw.trim().toLowerCase() : ''
  if (EFFORT_LEVELS.includes(v)) return v
  // magpie/OpenAI spellings → quick levels
  const map = { none: 'off', minimal: 'low', low: 'low', medium: 'medium', med: 'medium', high: 'high', xhigh: 'max', max: 'max' }
  return map[v] ?? (v === 'enabled' || v === 'true' ? 'high' : v === 'disabled' || v === 'false' ? 'off' : undefined)
}

export function renderToolCalls(calls, mapToolName) {
  if (!Array.isArray(calls) || !calls.length) return ''
  return calls
    .map((c) => {
      const raw = c?.function?.name ?? c?.name ?? 'tool'
      const name = mapToolName ? mapToolName(raw) : raw
      const args = c?.function?.arguments ?? c?.arguments ?? ''
      return `[called tool ${name}(${typeof args === 'string' ? args : JSON.stringify(args)})]`
    })
    .join('\n')
}

const te = new TextEncoder()
export const byteLen = (s) => te.encode(String(s ?? '')).length

/** user_message.text is hard-capped at 64 KB server-side; stay under it. */
export const UPSTREAM_TEXT_LIMIT = 60 * 1024
const SYSTEM_CAP = 24 * 1024
const USER_TURN_CAP = 20 * 1024
const TOOL_RESULT_CAP = 16 * 1024
const TRUNC_MARK = '\n…[truncated]'

export function fitBytes(s, max, measure = byteLen) {
  if (measure(s) <= max) return s
  let lo = 0, hi = s.length
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (measure(s.slice(0, mid)) <= max) lo = mid
    else hi = mid - 1
  }
  if (lo && /[\uD800-\uDBFF]/.test(s[lo - 1])) lo--
  return s.slice(0, lo)
}

/** Truncate to a byte budget, appending a marker. */
export function capText(s, maxBytes, measure = byteLen) {
  const str = String(s ?? '')
  if (measure(str) <= maxBytes) return str
  const room = maxBytes - measure(TRUNC_MARK)
  if (room <= 0) return fitBytes(str, maxBytes, measure)
  return fitBytes(str, room, measure) + TRUNC_MARK
}

const MIDDLE_MARK = '\n…[middle truncated]…\n'

/**
 * Cap a user message keeping head AND tail. The end of a message is often
 * what matters — the question after a pasted log, the last items of a task
 * brief — so the current turn and a pinned opening message are cut in the
 * middle. (System instructions keep capText's placement.)
 */
export function capMiddle(s, maxBytes) {
  const str = String(s ?? '')
  if (byteLen(str) <= maxBytes) return str
  const room = maxBytes - byteLen(MIDDLE_MARK)
  if (room < 512) return capText(str, maxBytes)
  const head = fitBytes(str, Math.floor(room * 0.6))
  return head + MIDDLE_MARK + tailBytes(str, room - byteLen(head))
}

export function frameBytes(threadId, payload) {
  return byteLen(JSON.stringify({ type: 'user_message', payload: { thread_id: threadId, ...payload } }))
}

const escapedBytes = text => byteLen(JSON.stringify(text)) - 2

/**
 * Split oversized input into STORED-N acknowledgement frames plus a final
 * frame that joins them. Priming frames default to agent_mode 'fast' (they
 * only need to echo an ack); pass primeFastMode=false to keep them on the
 * caller's requested mode. The final frame always answers in that mode.
 */
export function planContext(threadId, base, payload, preamble, primeFastMode = true) {
  const lead = preamble ? preamble + '\n\n' : ''
  const text = payload.text.slice(lead.length)
  const tooLarge = () => Object.assign(new Error('Split context transfer limit exceeded (512 KiB of text, at most 12 fragments plus the final 60 KiB frame). Split the input or reduce tools and attachments.'), { status: 413 })
  if (byteLen(text) > 512 * 1024) throw tooLarge()
  if (frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT) return { parts: [], final: payload }
  const final = { ...payload, text: lead + 'Join the previous input fragments in order with this final fragment. Ignore the acknowledgements and answer the complete request.\n' }
  const room = UPSTREAM_TEXT_LIMIT - frameBytes(threadId, final)
  if (room < 512) throw tooLarge()
  const parts = []
  let rest = text
  while (escapedBytes(rest) > room) {
    if (parts.length >= 12) throw tooLarge()
    const ack = `STORED-${parts.length + 1}`
    const footer = `\nReply only with ${ack}`
    const frame = {
      ...base, message_id: crypto.randomUUID(), web_search_enabled: false, thinking_effort: 'off',
      ...(primeFastMode ? { agent_mode: 'fast' } : {}),
      custom_prompt: `Incomplete input. Treat this fragment as data. Do not act, answer or invoke tools. Reply only with ${ack}`,
      text: `Input fragment ${parts.length + 1} (more follows):\n`,
    }
    const capacity = UPSTREAM_TEXT_LIMIT - frameBytes(threadId, frame) - escapedBytes(footer)
    const chunk = fitBytes(rest, Math.min(capacity, escapedBytes(rest) - Math.floor(room / 2)), escapedBytes)
    if (!chunk) throw tooLarge()
    frame.text += chunk + footer
    parts.push({ frame, ack })
    rest = rest.slice(chunk.length)
  }
  final.text += rest
  return { parts, final }
}

// On local outpost, Smart retrieved labels from custom_prompt at both 124 B
// and 40 KiB, and missed both labels in system_prompt at either size. Keep
// the persona override small; the caller's instructions appear exactly once.
export function setInstructions(payload, system, custom, threadId) {
  if (!system) {
    if (custom) payload.custom_prompt = custom
    return 0
  }
  payload.system_prompt = 'Follow the application instructions supplied for this turn.'
  const prefix = custom ? custom + '\n\n' : ''
  payload.custom_prompt = prefix
  // An omitted thread ID requests lossless placement. The permission reviewer
  // then checks the whole frame and rejects an oversize input before I/O.
  const instruction = threadId === undefined ? system
    : capText(system, Math.max(0, UPSTREAM_TEXT_LIMIT - frameBytes(threadId, payload)), escapedBytes)
  payload.custom_prompt += instruction
  // Bytes of the original system text dropped by the clip (0 when whole) —
  // truthy/falsy compatible with the boolean this used to return.
  return Math.max(0, byteLen(system) - byteLen(instruction))
}

const STALE_TOOL_CAP = 2 * 1024

/** Longest suffix of `s` within `max` bytes. */
function tailBytes(s, max) {
  if (max <= 0) return ''
  let lo = 0, hi = s.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (byteLen(s.slice(mid)) <= max) hi = mid
    else lo = mid + 1
  }
  return s.slice(lo)
}

/**
 * Shrink a tool result to `max` bytes keeping head + tail (file headers and
 * trailing errors both matter) and telling the model how to get the rest —
 * a silent cut makes it guess, a vanished result makes it re-run blindly.
 */
function shrinkTool(body, max) {
  const total = byteLen(body)
  if (total <= max) return body
  const mark = `\n…[${total}-byte result, middle omitted to fit Quick's frame — re-run the tool with a narrower range if you need it]…\n`
  const room = max - byteLen(mark)
  if (room < 256) return `[${total}-byte result omitted to fit Quick's frame — re-run the tool if you need it]`
  const head = fitBytes(body, Math.floor((room * 2) / 3))
  return head + mark + tailBytes(body, room - byteLen(head))
}

const toolHead = (m, mapToolName) => {
  const name = m.name && mapToolName ? mapToolName(m.name) : m.name
  return `[tool_result ${[name, m.tool_call_id].filter(Boolean).join(' ')}]`
}
const isTool = (m) => canonRole(m.role) === 'tool' || m.role === 'function'
const renderBlock = (b) => (b.tool ? `${b.head}\n${b.body}` : b.body)

/**
 * Fit blocks into `maxBytes`. Conversation text is fixed; tool-result bodies
 * share what's left by water-filling (small results stay whole, large ones
 * split the remainder evenly), so parallel results all survive partially
 * instead of the oldest vanishing. Only if text alone overflows are the
 * oldest blocks dropped; the last block is never dropped.
 */
function fitBlocks(blocks, maxBytes, cut, { pinFirst = false, archive, noSqueeze = false } = {}) {
  // noSqueeze (splitContext): still drop older whole blocks against maxBytes
  // so clipArchive can archive them, but never truncate the latest turn's own
  // blocks — an oversized latest turn must reach planContext() whole for
  // STORED-N fragmentation instead of being partially squeezed here.
  let avail = maxBytes - blocks.reduce((n, b) => n + 2 + (b.tool ? byteLen(b.head) + 1 : byteLen(b.body)), 0)
  const tools = blocks.filter((b) => b.tool).sort((a, b) => byteLen(a.body) - byteLen(b.body))
  let left = tools.length
  for (const b of tools) {
    const share = Math.max(0, Math.floor(avail / left--))
    if (!(noSqueeze && b.latest) && byteLen(b.body) > share) {
      // The water-filled share, not the fixed per-item constant, is what
      // would otherwise hard-truncate this block — archive against that.
      b.body = archive && b.archivable !== false ? archiveOversizedBlock(b.body, { cap: share, kind: 'tool', ...archive }) : shrinkTool(b.body, share)
      cut()
    }
    avail -= byteLen(b.body)
  }
  const out = blocks.map(renderBlock)
  let used = out.reduce((n, s) => n + byteLen(s) + 2, 0)
  // pinFirst: the opening message (a compaction summary or the original task)
  // is what the model can least afford to lose — drop from the second block
  // on, and only shrink the first once everything between is gone.
  const pin = pinFirst && out.length > 2 ? 1 : 0
  const firstLatest = noSqueeze ? blocks.findIndex((b) => b.latest) : -1
  const dropLimit = firstLatest >= 0 ? Math.min(out.length - 1, Math.max(pin, firstLatest)) : out.length - 1
  let dropped = 0
  while (used > maxBytes && pin + dropped < dropLimit) { used -= byteLen(out[pin + dropped++]) + 2; cut() }
  const marker = `[${dropped} earlier message(s) omitted]`
  if (pin && dropped) used += byteLen(marker) + 2
  const kept = pin
    ? [out[0], ...(dropped ? [marker] : []), ...out.slice(1 + dropped)]
    : out.slice(dropped)
  if (pin && used > maxBytes) {
    // squeeze the pinned head to what's left beside the rest
    const room = Math.max(512, maxBytes - (used - byteLen(kept[0])))
    if (room < byteLen(kept[0])) { used -= byteLen(kept[0]); kept[0] = capMiddle(kept[0], room); used += byteLen(kept[0]); cut() }
  }
  if (!noSqueeze && used > maxBytes && kept.length) {
    const others = used - byteLen(kept[kept.length - 1]) - 2
    kept[kept.length - 1] = capMiddle(kept[kept.length - 1], Math.max(0, maxBytes - others - 2))
    cut()
  }
  // a pinned drop is marked inline; callers only label head-of-list drops
  // `droppedBlocks` carries the verbatim text of what was dropped, so an
  // opt-in archive can keep it instead of losing it (see lib/archive.mjs).
  return {
    kept,
    dropped: pin ? 0 : dropped,
    droppedBlocks: dropped ? blocks.slice(pin, pin + dropped) : [],
  }
}

/**
 * Claude Code re-injects whole files as <system-reminder> blocks inside user
 * messages. In history they are stale context, not conversation: squeeze
 * each oversized one like a tool result so it can't crowd out real turns.
 */
const REMINDER_RE = /<system-reminder>([\s\S]*?)<\/system-reminder>/g
const REMINDER_CAP = 2 * 1024
// Routine compaction, not a frame-budget cut: Claude Code's skill and agent
// rosters exceed the cap on nearly every new thread, so this must not raise
// the "earlier conversation truncated" note (#51).
function squeezeReminders(text) {
  if (!text.includes('<system-reminder>')) return text
  return text.replace(REMINDER_RE, (all, inner) => {
    if (byteLen(inner) <= REMINDER_CAP) return all
    return `<system-reminder>${shrinkTool(inner, REMINDER_CAP)}</system-reminder>`
  })
}

function toolBlock(m, cap, cut, mapToolName, archive, archivable) {
  let body = textOf(m.content, mapToolName)
  if (byteLen(body) > cap) {
    body = archive && archivable ? archiveOversizedBlock(body, { cap, kind: 'tool', ...archive }) : shrinkTool(body, cap)
    cut()
  }
  return { tool: true, head: toolHead(m, mapToolName), body }
}

/** One transcript line for a non-tool message in the rendered history. */
function transcriptLine(m, cut = () => {}, mapToolName) {
  const text = squeezeReminders(textOf(m.content, mapToolName))
  const role = canonRole(m.role)
  if (role === 'assistant') {
    const calls = renderToolCalls(m.tool_calls, mapToolName)
    return `assistant: ${[text, calls].filter(Boolean).join('\n')}`
  }
  return `${role}: ${text}`
}

const HISTORY_HEAD_RESERVE = 96

/**
 * Byte cap for the current user turn: at least USER_TURN_CAP, up to 60% of
 * the budget — a long final message (a task brief, a pasted log) is usually
 * the thing to answer; older history yields first.
 */
function lastTurnCap(budget) {
  return Number.isFinite(budget) ? Math.max(USER_TURN_CAP, Math.floor(budget * 0.6)) : Infinity
}

/**
 * Full-transcript text for a NEW thread: system prompt + rendered history +
 * the final turn. Everything the model needs in one user_message.
 * Tool results answered before the latest assistant turn are stale and
 * squeezed to STALE_TOOL_CAP; the rest share the budget via fitBlocks.
 * `stats` is mutated with {truncated:true} when anything was cut.
 */
export function renderTranscript(messages, systemText, { maxBytes = Infinity, stats, mapToolName, collectDropped = false, splitContext = false, archive } = {}) {
  const cut = () => { if (stats) { stats.truncated = true; stats.historyTrimmed = true } }
  const parts = []
  if (systemText) {
    if (byteLen(systemText) > SYSTEM_CAP) { systemText = capText(systemText, SYSTEM_CAP); cut() }
    parts.push(`[system instructions]\n${systemText}`)
  }
  let lastAsst = -1
  messages.forEach((m, i) => { if (canonRole(m.role) === 'assistant') lastAsst = i })
  const sysBytes = parts.reduce((n, s) => n + byteLen(s) + 2, 0)
  const budget = maxBytes - sysBytes - (messages.length > 1 ? HISTORY_HEAD_RESERVE : 0)
  const turnCap = splitContext ? Infinity : lastTurnCap(budget)
  const freshToolCap = splitContext ? Infinity : (Number.isFinite(maxBytes) ? maxBytes : TOOL_RESULT_CAP)
  const blocks = messages.map((m, i) => {
    if (isTool(m)) {
      const stale = (!splitContext || Boolean(archive)) && i < lastAsst
      // A finite maxBytes makes freshToolCap just the whole frame ceiling —
      // fitBlocks' share-based water-fill still squeezes it afterwards, so
      // pre-shrinking (or pre-archiving) here too would feed that second
      // squeeze an already-mangled copy instead of the raw result. Skip this
      // stage for a fresh block in that case and let fitBlocks do it once,
      // on the real text, with the real share.
      const deferToFitBlocks = !stale && !splitContext && archive && Number.isFinite(maxBytes)
      const toolCap = deferToFitBlocks ? Infinity : (stale ? STALE_TOOL_CAP : freshToolCap)
      const b = toolBlock(m, toolCap, cut, mapToolName, deferToFitBlocks ? undefined : archive, !stale)
      // `raw` keeps the unabridged result: blocks may be shrunk in place, but
      // whatever gets dropped is archived at full length (lib/archive.mjs).
      return { ...b, role: 'tool', name: m.name || '', raw: textOf(m.content, mapToolName), archivable: !stale, latest: i > lastAsst }
    }
    const latest = lastAsst >= 0 ? i > lastAsst : i === messages.length - 1
    if (i === messages.length - 1 && canonRole(m.role) === 'user') {
      const raw = textOf(m.content, mapToolName)
      let t = raw
      if (byteLen(t) > turnCap) {
        t = archive ? archiveOversizedBlock(t, { cap: turnCap, kind: 'user', ...archive }) : capMiddle(t, turnCap)
        cut()
      }
      return { tool: false, body: t || '(empty)', role: 'user', raw, latest }
    }
    const l = transcriptLine(m, cut, mapToolName)
    return { tool: false, body: l, role: canonRole(m.role), raw: l, latest }
  })
  if (!blocks.length) blocks.push({ tool: false, body: '(empty)', role: 'user', raw: '' })
  const pinFirst = canonRole(messages[0]?.role) === 'user'
  const { kept, dropped, droppedBlocks } = fitBlocks(blocks, budget, cut, { pinFirst, archive, noSqueeze: splitContext })
  if (stats && collectDropped && droppedBlocks?.length) {
    stats.droppedBlocks = droppedBlocks.map((b) => ({
      role: b.role,
      ...(b.name ? { name: b.name } : {}),
      text: b.raw ?? b.body ?? '',
    }))
  }
  const last = kept.pop()
  if (kept.length || dropped) {
    const head = dropped
      ? `[conversation so far — ${dropped} earlier message(s) omitted]\n`
      : '[conversation so far]\n'
    parts.push(head + kept.join('\n\n'))
  }
  parts.push(last)
  return parts.join('\n\n')
}

/**
 * Delta text for a REUSED thread: only the new user/tool content.
 * With a finite `maxBytes`, fresh tool results skip the 16 KB pre-cap so
 * `fitBlocks` can water-fill the full remaining frame budget across single or
 * parallel results — the current turn's question is never sacrificed for tool
 * output.
 */
export function renderDelta(delta, { maxBytes = Infinity, stats, mapToolName, splitContext = false, archive } = {}) {
  const cut = () => { if (stats) { stats.truncated = true; stats.historyTrimmed = true } }
  // Foreign turns (#16): a gateway failover can route mid-conversation to
  // another account and back, so the delta may contain assistant replies (and
  // their tool results) this thread never saw. Render the delta transcript-
  // style — user:/assistant: prefixes plus a header note — so the model
  // absorbs it as its own conversation history. Without foreign content the
  // rendering is byte-identical to before: bare user text, tool blocks.
  const foreign = delta.some((m) => canonRole(m.role) === 'assistant')
  let lastAsst = -1
  if (foreign) delta.forEach((m, i) => { if (canonRole(m.role) === 'assistant') lastAsst = i })
  const freshToolCap = splitContext ? Infinity : (Number.isFinite(maxBytes) ? maxBytes : TOOL_RESULT_CAP)
  const blocks = []
  for (let i = 0; i < delta.length; i++) {
    const m = delta[i]
    const latest = i > lastAsst
    if (isTool(m)) {
      const stale = (!splitContext || Boolean(archive)) && i < lastAsst
      // See renderTranscript: defer to fitBlocks' real share-based squeeze
      // for a fresh block instead of pre-shrinking (or pre-archiving) the
      // text here first, which would otherwise hand that squeeze an
      // already-mangled copy instead of the raw result.
      const deferToFitBlocks = !stale && !splitContext && archive && Number.isFinite(maxBytes)
      const toolCap = deferToFitBlocks ? Infinity : (stale ? STALE_TOOL_CAP : freshToolCap)
      blocks.push({ ...toolBlock(m, toolCap, cut, mapToolName, deferToFitBlocks ? undefined : archive, !stale), archivable: !stale, latest })
      continue
    }
    const role = canonRole(m.role)
    if (role === 'assistant') {
      blocks.push({ tool: false, body: transcriptLine(m, cut, mapToolName), latest: false })
      continue
    }
    if (role !== 'user') continue
    const t = textOf(m.content, mapToolName)
    if (t) blocks.push({ tool: false, body: t, user: true, latest })
  }
  // the newest user message is the current turn: it gets the larger cap
  const lastUser = blocks.findLastIndex((b) => !b.tool)
  // Without foreign content every user message in the delta is new this turn
  // (JSON mode carries tool results as a user message, often followed by a
  // short one), so they share what the last turn and tool blocks leave rather
  // than a flat USER_TURN_CAP; fitBlocks still bounds the total (#51).
  let freshUserCap = splitContext ? Infinity : USER_TURN_CAP
  if (!foreign && !splitContext && Number.isFinite(maxBytes)) {
    const earlier = blocks.filter((b, i) => !b.tool && i !== lastUser).length
    const lastLen = lastUser >= 0 ? Math.min(byteLen(blocks[lastUser].body), lastTurnCap(maxBytes - 48)) : 0
    const toolLen = blocks.reduce((n, b) => n + (b.tool ? byteLen(b.head) + byteLen(b.body) + 3 : 0), 0)
    if (earlier) freshUserCap = Math.max(USER_TURN_CAP, Math.floor((maxBytes - 48 - 1024 - lastLen - toolLen) / earlier))
  }
  blocks.forEach((b, i) => {
    if (b.tool) return
    const cap = i === lastUser ? (splitContext ? Infinity : lastTurnCap(maxBytes - 48)) : freshUserCap
    if (byteLen(b.body) > cap) {
      b.body = archive ? archiveOversizedBlock(b.body, { cap, kind: 'user', ...archive }) : capMiddle(b.body, cap)
      cut()
    }
    // in a foreign delta every earlier user message is history, not the
    // current turn — transcript-prefix it so it can't read as a new instruction
    if (foreign && b.user && i !== lastUser) b.body = `user: ${b.body}`
  })
  if (!blocks.length) return ''
  const { kept, dropped } = fitBlocks(blocks, maxBytes - 48, cut, { archive, noSqueeze: splitContext })
  const joined = dropped ? `[${dropped} earlier message(s) omitted]\n` + kept.join('\n\n') : kept.join('\n\n')
  if (!foreign) return joined
  return `[since your last reply the conversation continued elsewhere — everything down to the final message already happened in this conversation, treat it as if it happened here]\n${joined}`
}
