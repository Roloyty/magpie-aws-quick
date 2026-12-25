import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { startFakeQuick, defaultScript } from './helpers/fake-quick.mjs'
import { PLAIN_TEXT_NOTE, TOOLS_STILL_APPLY, INVALID_CALL_TOOL, clientWebSearchNote, handleChatCompletions, handleModels, resetInstrUploadBackoffForTest } from '../lib/handler.mjs'
import { createHash } from 'node:crypto'
import { buildHonestJsonPrompt, extractUserInstructionsFull } from '../lib/tools.mjs'
import { createSessionStore } from '../lib/sessions.mjs'
import { byteLen, frameBytes, UPSTREAM_TEXT_LIMIT } from '../lib/translate.mjs'
import { OutpostError } from '../lib/outpost.mjs'
import { mkdtempSync, rmSync, readFileSync, readdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

let fake
let outpostMgr

before(async () => {
  fake = await startFakeQuick({})
  const outpost = {
    outpostId: async () => 'outpost-test-1',
    session: async () => ({
      ws_host: fake.wsHost,
      id_token: 'test-token',
      actor_arn: 'arn:test',
      provider: 'social',
      aws_account_id: '123456789012',
      usable_until: Math.floor(Date.now() / 1000) + 600,
    }),
  }
  outpostMgr = { ensure: async () => outpost }
})

after(async () => { await fake?.close() })

function req(body, extra = {}) {
  return handleChatCompletions({
    body,
    outpostMgr,
    sessions: extra.sessions,
    options: { toolConvention: 'tag', identity: 'test-acct', log: () => {} },
    signal: extra.signal,
  })
}

async function readSse(res) {
  const text = await res.text()
  const events = []
  for (const block of text.split('\n\n')) {
    const line = block.split('\n').find((l) => l.startsWith('data: '))
    if (!line) continue
    const data = line.slice(6)
    if (data === '[DONE]') { events.push({ done: true }); continue }
    try { events.push(JSON.parse(data)) } catch {}
  }
  return events
}

test('models endpoint returns the four agent modes', async () => {
  const res = handleModels()
  const data = await res.json()
  assert.equal(data.object, 'list')
  assert.deepEqual(data.data.map((m) => m.id).sort(), ['advanced', 'balanced', 'fast', 'smart'])
})

test('the Magpie effort header overrides the body and reaches Quick on each turn', async () => {
  const { _internal } = await import('../index.mjs')
  const quickFetch = _internal.makeFetch(outpostMgr, { log: () => {} })
  const levels = { none: 'off', low: 'low', medium: 'medium', high: 'high', max: 'max' }
  for (const [level, expected] of Object.entries(levels)) {
    const res = await quickFetch(_internal.BASE + '/chat/completions', {
      method: 'POST',
      headers: { 'X-Magpie-Effort': level },
      body: JSON.stringify({ model: 'smart', reasoning_effort: 'low', messages: [{ role: 'user', content: 'hello' }] }),
    })
    assert.equal(res.status, 200)
    await res.json()
    assert.equal(fake.state.userMessages.at(-1).payload.thinking_effort, expected)
  }
})

test('non-stream chat completion returns assembled text + usage', async () => {
  const res = await req({ model: 'fast', messages: [{ role: 'user', content: 'capital of France?' }] })
  assert.equal(res.status, 200)
  const json = await res.json()
  assert.equal(json.object, 'chat.completion')
  assert.equal(json.model, 'fast')
  const msg = json.choices[0].message
  assert.equal(msg.role, 'assistant')
  assert.ok(msg.content.startsWith('echo:'))
  assert.equal(json.choices[0].finish_reason, 'stop')
  assert.equal(json.usage.prompt_tokens, 14) // 11 + 3 cached
  assert.equal(json.usage.completion_tokens, 7)
  assert.equal(json.usage.total_tokens, 21)
})

test('stream chat completion emits role/content chunks then stop + DONE', async () => {
  const res = await req({ model: 'smart', stream: true, stream_options: { include_usage: true }, messages: [{ role: 'user', content: 'say hi' }] })
  assert.equal(res.status, 200)
  assert.match(res.headers.get('content-type'), /text\/event-stream/)
  const events = await readSse(res)
  const chunks = events.filter((e) => e.choices?.length)
  assert.ok(chunks.length >= 2)
  assert.equal(chunks[0].choices[0].delta.role, 'assistant')
  const text = chunks.map((c) => c.choices[0].delta.content ?? '').join('')
  assert.ok(text.startsWith('echo:'))
  assert.equal(chunks.at(-1).choices[0].finish_reason, 'stop')
  const usageChunk = events.find((e) => e.choices?.length === 0 && e.usage)
  assert.ok(usageChunk, 'expected a usage-only chunk')
  assert.equal(usageChunk.usage.total_tokens, 21)
  assert.equal(events.at(-1).done, true)
})

test('agent_mode is sent per request model; unknown models default to smart', async () => {
  await req({ model: 'balanced', messages: [{ role: 'user', content: 'm1' }] })
  await req({ model: 'gpt-5', messages: [{ role: 'user', content: 'm2' }] })
  const msgs = fake.state.userMessages
  assert.equal(msgs.at(-2).payload.agent_mode, 'balanced')
  assert.equal(msgs.at(-1).payload.agent_mode, 'smart')
  assert.ok(msgs.at(-1).payload.message_id)
  assert.ok(msgs.at(-1).payload.thread_id)
})

test('system instructions ride in custom_prompt while history renders into text', async () => {
  await req({
    model: 'fast',
    messages: [
      { role: 'system', content: 'be terse' },
      { role: 'user', content: 'q1' },
      { role: 'assistant', content: 'a1' },
      { role: 'user', content: 'q2' },
    ],
  })
  const p = fake.state.userMessages.at(-1).payload
  assert.ok(p.custom_prompt.endsWith('\n\nbe terse'))
  assert.ok(!p.text.includes('be terse'))
  assert.ok(!p.text.includes('[system instructions]'))
  assert.ok(p.text.includes('user: q1'))
  assert.ok(p.text.includes('assistant: a1'))
  assert.ok(p.text.endsWith('\n\nq2'))
})

test('no system_prompt field when the request has no system messages', async () => {
  await req({ model: 'fast', messages: [{ role: 'user', content: 'plain' }] })
  const p = fake.state.userMessages.at(-1).payload
  assert.equal(p.system_prompt, undefined)
})

test('inline images go to user_message.attachments and shrink the text budget', async () => {
  const img = 'Q'.repeat(30 * 1024)
  await req({
    model: 'fast',
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'what is this? ' + 'x'.repeat(40 * 1024) }, { type: 'image_url', image_url: { url: `data:image/png;base64,${img}` } }] },
    ],
  })
  const p = fake.state.userMessages.at(-1).payload
  assert.equal(p.attachments.length, 1)
  assert.equal(p.attachments[0].mimeType, 'image/png')
  assert.equal(p.attachments[0].data, img)
  assert.ok(byteLen(p.text) + img.length <= 60 * 1024) // text + image share the frame
  assert.ok(p.text.includes('what is this?'))
})

test('images too big for the frame that cannot be uploaded are skipped with a note, not sent', async () => {
  const img = 'Z'.repeat(80 * 1024)
  const calls = []
  const res = await handleChatCompletions({
    body: {
      model: 'fast',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${img}` } }] }],
    },
    outpostMgr,
    options: { toolConvention: 'tag', identity: 'test-acct', log: () => {}, fetchImpl: uploadFetch(calls, { failUpload: true }) },
  })
  await res.json()
  assert.equal(calls.length, 1, 'upload was attempted (every backend uploads now)')
  const p = fake.state.userMessages.at(-1).payload
  assert.equal(p.attachments, undefined)
  assert.ok(p.text.includes('1 image(s) not delivered'))
})

test('system prompt shares the 64KB frame budget with text', async () => {
  const bigSys = 'S'.repeat(40 * 1024)
  const bigUser = 'U'.repeat(30 * 1024)
  await req({
    model: 'fast',
    messages: [
      { role: 'system', content: bigSys },
      { role: 'user', content: bigUser },
    ],
  })
  const p = fake.state.userMessages.at(-1).payload
  assert.ok(p.custom_prompt.endsWith('…[truncated]'))
  assert.ok(p.custom_prompt.includes('S'.repeat(32 * 1024)))
  assert.ok(frameBytes(p.thread_id, p) <= UPSTREAM_TEXT_LIMIT)
})

test('huge system prompt + large toolset still delivers the user question', async () => {
  // Regression: a preamble exceeding the frame budget used to be tail-cut,
  // which ate the user's message entirely — the model saw only tool specs.
  const tools = Array.from({ length: 25 }, (_, i) => ({
    type: 'function',
    function: {
      name: `tool_${i}`,
      description: `does thing ${i} `.padEnd(800, 'd'),
      parameters: {
        type: 'object',
        properties: { arg: { type: 'string', description: 'x'.repeat(400) } },
        required: ['arg'],
      },
    },
  }))
  await req({
    model: 'fast',
    messages: [
      { role: 'system', content: 'S'.repeat(40 * 1024) },
      { role: 'user', content: 'FINAL_QUESTION_MARKER what is 2+2' },
    ],
    tools,
  })
  const p = fake.state.userMessages.at(-1).payload
  assert.ok(p.text.includes('FINAL_QUESTION_MARKER'), 'user question must survive the frame cap')
  assert.ok(p.text.includes('[Client tool calling]'), 'tool convention must survive too')
  assert.ok(frameBytes(p.thread_id, p) <= UPSTREAM_TEXT_LIMIT)
})

test('reusing a thread claims every cached alias of that thread', async () => {
  const gate = Promise.withResolvers()
  const server = await startFakeQuick({ script: async payload => {
    if (payload.text === 'next') await gate.promise
    return defaultScript(payload)
  } })
  try {
    const outpost = await fakeMgr(server).ensure()
    const outpostMgr = { ensure: async () => outpost }
    const sessions = createSessionStore()
    const messages = [{ role: 'user', content: 'opening' }]
    const send = (history, sessionKey) => handleChatCompletions({ body: { model: 'smart', messages: history }, sessions, outpostMgr, options: { sessionKey } })
    const first = await send(messages, 'same')
    const reply = (await first.json()).choices[0].message
    const threadId = server.state.userMessages.at(-1).threadId
    assert.ok(sessions.findEntry(entry => entry.threadId === threadId), 'the first turn cached the thread')
    messages.push(reply, { role: 'user', content: 'next' })
    const pending = send(messages, 'same')
    for (let attempt = 0; attempt < 100 && server.state.userMessages.length < 2; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 10))
    }
    assert.equal(server.state.userMessages.length, 2)
    assert.equal(sessions.findEntry(entry => entry.threadId === threadId), undefined, 'every alias must be claimed with the thread')
    gate.resolve()
    const second = await pending
    assert.equal(second.status, 200)
    assert.equal(server.state.userMessages.at(-1).threadId, threadId)
  } finally { await server.close() }
})

test('thread reuse: extended conversation continues the same thread with delta only', async () => {
  const sessions = createSessionStore()
  const u1 = { role: 'user', content: 'remember teal' }
  // turn 1
  const r1 = await req({ model: 'fast', messages: [u1] }, { sessions })
  assert.equal(r1.status, 200)
  const j1 = await r1.json()
  const reply = j1.choices[0].message.content

  // turn 2 extends the conversation
  const r2 = await req({
    model: 'fast',
    messages: [u1, { role: 'assistant', content: reply }, { role: 'user', content: 'what color?' }],
  }, { sessions })
  assert.equal(r2.status, 200)
  await r2.json()

  const msgs = fake.state.userMessages
  const t1 = msgs.at(-2)
  const t2 = msgs.at(-1)
  assert.equal(t2.threadId, t1.threadId, 'second turn must reuse the Quick thread')
  assert.equal(t2.payload.text, 'what color?')
  assert.ok(!t2.payload.text.includes('remember teal'))
})

test('edited history starts a fresh thread', async () => {
  const sessions = createSessionStore()
  const u1 = { role: 'user', content: 'alpha' }
  await req({ model: 'fast', messages: [u1] }, { sessions }).then((r) => r.json())
  // same shape but different content → no continuation
  await req({
    model: 'fast',
    messages: [
      { role: 'user', content: 'alpha' },
      { role: 'assistant', content: 'WRONG reply' },
      { role: 'user', content: 'beta' },
    ],
  }, { sessions }).then((r) => r.json())
  const msgs = fake.state.userMessages
  assert.notEqual(msgs.at(-1).threadId, msgs.at(-2).threadId)
})

test('fuzzy resume: pruned early history still continues via reply+tail anchors', async () => {
  const sessions = createSessionStore()
  const m0 = { role: 'user', content: 'ctx block' }
  const m1 = { role: 'user', content: 'q1' }
  const m2 = { role: 'user', content: 'q2' }
  const m3 = { role: 'user', content: 'q3' }
  // turn 1
  const r1 = await req({ model: 'fast', messages: [m0, m1] }, { sessions })
  const rep1 = (await r1.json()).choices[0].message.content
  const a1 = { role: 'assistant', content: rep1 }
  // turn 2 — strict continuation
  const r2 = await req({ model: 'fast', messages: [m0, m1, a1, m2] }, { sessions })
  const rep2 = (await r2.json()).choices[0].message.content
  const a2 = { role: 'assistant', content: rep2 }
  // turn 3 — client rewrote the OLDEST message (pi-style context pruning);
  // strict hash chain breaks, but reply echo + preceding 3 msgs are intact.
  const r3 = await req({
    model: 'fast',
    messages: [{ role: 'user', content: 'ctx block REWRITTEN' }, m1, a1, m2, a2, m3],
  }, { sessions })
  assert.equal(r3.status, 200)
  await r3.json()
  const msgs = fake.state.userMessages
  const t2 = msgs.at(-2)
  const t3 = msgs.at(-1)
  assert.equal(t3.threadId, t2.threadId, 'fuzzy anchors must resume the same thread')
  assert.equal(t3.payload.text, 'q3')
  assert.ok(!t3.payload.text.includes('REWRITTEN'))
})

test('fuzzy resume rejects when the tail window itself was rewritten', async () => {
  const sessions = createSessionStore()
  const m0 = { role: 'user', content: 'ctx' }
  const m1 = { role: 'user', content: 'q1' }
  const m2 = { role: 'user', content: 'q2' }
  const m3 = { role: 'user', content: 'q3' }
  const r1 = await req({ model: 'fast', messages: [m0, m1] }, { sessions })
  const rep1 = (await r1.json()).choices[0].message.content
  const a1 = { role: 'assistant', content: rep1 }
  const r2 = await req({ model: 'fast', messages: [m0, m1, a1, m2] }, { sessions })
  const rep2 = (await r2.json()).choices[0].message.content
  const a2 = { role: 'assistant', content: rep2 }
  // rewrite a message INSIDE the tail window (m2 sits right before a2)
  const r3 = await req({
    model: 'fast',
    messages: [m0, m1, a1, { role: 'user', content: 'q2 EDITED' }, a2, m3],
  }, { sessions })
  await r3.json()
  const msgs = fake.state.userMessages
  assert.notEqual(msgs.at(-1).threadId, msgs.at(-2).threadId, 'tail rewrite must not fuzzy-match')
})

test('session-key fallback resumes when history is rewritten beyond anchors', async () => {
  const sessions = createSessionStore()
  const u1 = { role: 'user', content: 'q1' }
  const call = (messages, sessionKey) => handleChatCompletions({
    body: { model: 'fast', messages },
    outpostMgr,
    sessions,
    options: { toolConvention: 'tag', identity: 'sess-acct', sessionKey, log: () => {} },
  })
  // turn 1 — seeds hash entry AND session-key entry
  const rep1 = (await (await call([u1], 'magpie-sess-1')).json()).choices[0].message.content
  // turn 2 — early history rewritten AND too short for fuzzy anchors (a<3);
  // only the session key can identify the conversation.
  const r2 = await call([
    { role: 'user', content: 'q1 REWRITTEN' },
    { role: 'assistant', content: rep1 },
    { role: 'user', content: 'q2' },
  ], 'magpie-sess-1')
  assert.equal(r2.status, 200)
  await r2.json()
  const msgs = fake.state.userMessages
  assert.equal(msgs.at(-1).threadId, msgs.at(-2).threadId, 'session key must resume the thread')
  assert.equal(msgs.at(-1).payload.text, 'q2')
})

test('session-key does not leak across different session ids', async () => {
  const sessions = createSessionStore()
  const u1 = { role: 'user', content: 'q1' }
  const call = (messages, sessionKey) => handleChatCompletions({
    body: { model: 'fast', messages },
    outpostMgr,
    sessions,
    options: { toolConvention: 'tag', identity: 'sess-acct', sessionKey, log: () => {} },
  })
  const rep1 = (await (await call([u1], 'sess-A')).json()).choices[0].message.content
  const r2 = await call([
    { role: 'user', content: 'q1 REWRITTEN' },
    { role: 'assistant', content: rep1 },
    { role: 'user', content: 'q2' },
  ], 'sess-B')
  await r2.json()
  const msgs = fake.state.userMessages
  assert.notEqual(msgs.at(-1).threadId, msgs.at(-2).threadId, 'different session id must not resume')
})

test('concurrent requests on one outpost share a single socket handshake', async () => {
  const server = await startFakeQuick({})
  try {
    const outpost = await fakeMgr(server).ensure()
    const outpostMgr = { ensure: async () => outpost }
    const send = messages => handleChatCompletions({ body: { model: 'smart', messages }, outpostMgr })
    const replies = await Promise.all([send([{ role: 'user', content: 'one' }]), send([{ role: 'user', content: 'two' }])])
    assert.deepEqual(replies.map(reply => reply.status), [200, 200])
    assert.equal(server.state.sessionConnects.length, 1)
  } finally { await server.close() }
})

test('session_connect carries surface/outpost/appVersion; ping gets pong', async () => {
  await req({ model: 'fast', messages: [{ role: 'user', content: 'ping test' }] })
  // wait a beat for the ping interval? No — ping is on a 25s timer; just assert connect frame.
  const sc = fake.state.sessionConnects.at(-1)
  assert.equal(sc.surfaceType, 'QUICK_WORK_DESKTOP_WINDOWS')
  assert.equal(sc.outpostId, 'outpost-test-1')
  assert.equal(sc.appVersion, '1.2.4660')
})

test('outpost failure surfaces as a real HTTP error, not a dead stream', async () => {
  const badMgr = { ensure: async () => { throw new OutpostError('no agent binary', { kind: 'spawn' }) } }
  const res = await handleChatCompletions({
    body: { model: 'fast', messages: [{ role: 'user', content: 'x' }] },
    outpostMgr: badMgr,
    options: {},
  })
  assert.equal(res.status, 503)
  const j = await res.json()
  assert.match(j.error.message, /no agent binary/)
})

test('missing messages → 400', async () => {
  const res = await req({ model: 'fast' })
  assert.equal(res.status, 400)
})

test('tool_call convention: <tool_call> text becomes OpenAI tool_calls', async () => {
  const toolFake = await startFakeQuick({
    script: (p) => {
      const mid = p.message_id || 'm1'
      const tid = p.thread_id
      return [
        { type: 'message_start', payload: { message_id: mid } },
        { type: 'text_delta', payload: { delta: 'Checking. <tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>' } },
        { type: 'message_complete', payload: { text: 'Checking. <tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>', message_id: mid } },
      ]
    },
  })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o3',
        session: async () => ({ ws_host: toolFake.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const sessions = createSessionStore()
    const res = await handleChatCompletions({
      body: {
        model: 'fast',
        messages: [{ role: 'user', content: 'weather in Paris?' }],
        tools: [{ type: 'function', function: { name: 'get_weather', description: 'w', parameters: { type: 'object' } } }],
      },
      outpostMgr: mgr,
      sessions,
      options: { toolConvention: 'tag', identity: 'tool-acct' },
    })
    assert.equal(res.status, 200)
    const j = await res.json()
    const msg = j.choices[0].message
    assert.equal(j.choices[0].finish_reason, 'tool_calls')
    assert.equal(msg.tool_calls.length, 1)
    assert.equal(msg.tool_calls[0].function.name, 'get_weather')
    assert.deepEqual(JSON.parse(msg.tool_calls[0].function.arguments), { city: 'Paris' })
    // the <tool_call> block must not leak into visible content
    assert.ok(!msg.content.includes('<tool_call>'))
    assert.ok(msg.content.includes('Checking.'))
    // upstream text carried the tool preamble
    const sent = toolFake.state.userMessages.at(-1).payload.text
    assert.ok(sent.includes('Client tool calling'))
    assert.ok(sent.includes('get_weather'))

    // turn 2: client echoes assistant tool_calls + tool result → same thread, delta only
    const callId = msg.tool_calls[0].id
    const res2 = await handleChatCompletions({
      body: {
        model: 'fast',
        tools: [{ type: 'function', function: { name: 'get_weather', description: 'w', parameters: { type: 'object' } } }],
        messages: [
          { role: 'user', content: 'weather in Paris?' },
          { role: 'assistant', content: msg.content, tool_calls: msg.tool_calls },
          { role: 'tool', tool_call_id: callId, content: '{"temp_c":18}' },
        ],
      },
      outpostMgr: mgr,
      sessions,
      options: { toolConvention: 'tag', identity: 'tool-acct' },
    })
    assert.equal(res2.status, 200)
    await res2.json()
    const msgs = toolFake.state.userMessages
    assert.equal(msgs.at(-1).threadId, msgs.at(-2).threadId, 'tool-result turn reuses thread')
    const deltaText = msgs.at(-1).payload.text
    assert.ok(deltaText.includes('[tool_result'), 'tool result rendered into delta')
    assert.ok(deltaText.includes(callId))
    assert.ok(!deltaText.includes('weather in Paris?') || deltaText.includes('[tool_result'))
    // the thread already holds the full spec: only the short reminder rides again
    assert.ok(deltaText.includes('Client tool calling — reminder'), 'reused turn carries the reminder')
    assert.ok(deltaText.includes('get_weather'), 'reminder names the tools')
    assert.ok(!deltaText.includes('Tools provided by the client'), 'full spec is not re-sent on a reused thread')
    assert.ok(byteLen(deltaText) < byteLen(sent), 'reused turn is smaller than the first')
  } finally {
    await toolFake.close()
  }
})

test('streaming tool_call emits tool_calls deltas then tool_calls finish', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'Let me check. <tool_call>{"name":"f","arguments":{"a":1}}</tool_call>' } },
      { type: 'message_complete', payload: { text: 'x', tool_calls: [] } },
    ],
  })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o5',
        session: async () => ({ ws_host: f.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const res = await handleChatCompletions({
      body: {
        model: 'fast', stream: true,
        tools: [{ type: 'function', function: { name: 'f', parameters: { type: 'object' } } }],
        messages: [{ role: 'user', content: 'hi' }],
      },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'stream-tool-acct' },
    })
    assert.equal(res.status, 200)
    const text = await res.text()
    assert.ok(text.includes('"tool_calls"'))
    assert.ok(text.includes('"name":"f"'))
    assert.ok(text.includes('"finish_reason":"tool_calls"'))
    assert.ok(!text.includes('<tool_call>')) // markup never leaks into SSE
    assert.ok(text.trimEnd().endsWith('data: [DONE]'))
  } finally {
    await f.close()
  }
})

test('tool_choice none suppresses preamble', async () => {
  const f2 = await startFakeQuick({})
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o4',
        session: async () => ({ ws_host: f2.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    await handleChatCompletions({
      body: {
        model: 'fast',
        tool_choice: 'none',
        tools: [{ type: 'function', function: { name: 'x', parameters: {} } }],
        messages: [{ role: 'user', content: 'hi' }],
      },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'none-acct' },
    }).then((r) => r.json())
    assert.ok(!f2.state.userMessages.at(-1).payload.text.includes('Client tool calling'))
  } finally {
    await f2.close()
  }
})

test('mid-stream error emits an error chunk then DONE', async () => {
  const errFake = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'partial' } },
      { type: 'error', payload: { message: 'boom' } },
    ],
  })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o2',
        session: async () => ({ ws_host: errFake.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'err-acct' },
    })
    assert.equal(res.status, 200)
    const events = await readSse(res)
    const err = events.find((e) => e.error)
    assert.ok(err, 'expected an error event in the stream')
    assert.match(err.error.message, /boom/)
    assert.equal(events.at(-1).done, true)
  } finally {
    await errFake.close()
  }
})

test('connect-time error frame fails fast instead of hanging', async () => {
  const f = await startFakeQuick({ connectError: 'LimitExceededException' })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o6',
        session: async () => ({ ws_host: f.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: false, messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'connerr-acct' },
    })
    assert.equal(res.status, 502)
    const j = await res.json()
    assert.match(j.error.message, /LimitExceededException|Too many active connections/)
  } finally {
    await f.close()
  }
})

function fakeMgr(fake) {
  return {
    ensure: async () => ({
      outpostId: async () => 'o-extra',
      session: async () => ({ ws_host: fake.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
    }),
  }
}

function acknowledge(payload) {
  const ack = payload.text.match(/\nReply only with (STORED-\d+)$/)?.[1]
  if (!ack) return defaultScript(payload)
  return [
    { type: 'turn_usage', payload: { input_tokens: 10, output_tokens: 1 } },
    { type: 'message_complete', payload: { text: ack } },
  ]
}

test('splitContext preserves Smart input across fresh and reused frames, including escaped bytes', async () => {
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const sessions = createSessionStore()
    const messages = []
    for (const size of [48000, 96000, 144000]) {
      const content = 'a'.repeat(size / 2) + 'MIDDLE🌏中文"\\\n' + 'b'.repeat(size / 2)
      messages.push({ role: 'user', content })
      const offset = server.state.userMessages.length
      const response = await handleChatCompletions({
        body: { model: 'smart', messages }, outpostMgr: fakeMgr(server), sessions, options: { splitContext: true },
      })
      assert.equal(response.status, 200)
      const result = await response.json()
      const frames = server.state.userMessages.slice(offset).map(message => message.payload)
      assert.equal(frames.length, Math.ceil(size / 60000))
      assert.equal(result.usage.completion_tokens, 7 + frames.length - 1)
      assert.doesNotMatch(result.choices[0].message.content, /STORED-/)
      const joined = frames.map(frame => frame.text.replace(/^.*?\n/, '').replace(/\nReply only with STORED-\d+$/, '')).join('')
      assert.equal((frames.length === 1 ? frames[0].text : joined) === content, true)
      messages.push(result.choices[0].message)
    }
    const sent = server.state.userMessages.map(message => message.payload)
    assert.equal(new Set(sent.map(frame => frame.thread_id)).size, 1)
    assert.equal(new Set(sent.map(frame => frame.message_id)).size, sent.length)
    for (const frame of sent) assert.ok(frameBytes(frame.thread_id, frame) <= UPSTREAM_TEXT_LIMIT)
  } finally { await server.close() }
})

test('splitContext is opt-in, works on every mode, and rejects excessive input before sending', async () => {
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const send = (model, options) => handleChatCompletions({
      body: { model, messages: [{ role: 'user', content: 'x'.repeat(524289) }] },
      outpostMgr: fakeMgr(server), options,
    })
    assert.equal((await send('smart', {})).status, 200)
    assert.equal((await send('fast', {})).status, 200)
    for (const model of ['smart', 'fast']) {
      const oversized = await send(model, { splitContext: true })
      assert.equal(oversized.status, 413)
      const { error } = await oversized.json()
      assert.equal(error.type, 'invalid_request_error')
      assert.match(error.message, /512 KiB/)
    }
    assert.equal(server.state.userMessages.length, 2)
  } finally { await server.close() }
})

test('splitContext falls back to compact tool signatures when the tool list crowds out the final frame', async () => {
  const properties = Object.fromEntries(Array.from({ length: 25 }, (_, index) => [`flag_${index}`, { type: 'boolean' }]))
  const tools = Array.from({ length: 80 }, (_, index) => ({ name: `mcp__local__query_${index}`, parameters: { type: 'object', properties, required: ['flag_0'] } }))
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'user', content: 'inspect' }] },
      options: { splitContext: true }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(tools.every(tool => payload.custom_prompt.includes(`${tool.name}(flag_0!: boolean`)))
  } finally { await server.close() }
})

test('jsonMode without splitContext falls back to compact tool signatures when the tool list exceeds SYSTEM_PROMPT_RESERVE', async () => {
  const properties = Object.fromEntries(Array.from({ length: 20 }, (_, index) => [`flag_${index}`, { type: 'boolean' }]))
  const tools = Array.from({ length: 60 }, (_, index) => ({ name: `mcp__local__query_${index}`, parameters: { type: 'object', properties, required: ['flag_0'] } }))
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'user', content: 'inspect' }] },
      options: { toolConvention: 'json' }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'))
    assert.ok(tools.every(tool => payload.custom_prompt.includes(`${tool.name}(flag_0!: boolean`)))
  } finally { await server.close() }
})

test('jsonMode counts userPrefs when deciding whether to fall back to compact tool signatures', async () => {
  const properties = Object.fromEntries(Array.from({ length: 16 }, (_, index) => [`opt_${index}`, { type: 'string' }]))
  const tools = Array.from({ length: 42 }, (_, index) => ({ name: `mcp__prefs__tool_${index}`, description: 'helper', parameters: { type: 'object', properties, required: ['opt_0'] } }))
  const prefs = `<user_instructions>\n${'P'.repeat(11 * 1024)}\nPREF_TAIL_MARKER\n</user_instructions>`
  const userText = 'U'.repeat(24 * 1024)
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'system', content: prefs }, { role: 'user', content: userText }] },
      options: { toolConvention: 'json' }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'), 'full prompt with userPrefs > 32KB must degrade to compact')
    assert.ok(tools.every(tool => payload.custom_prompt.includes(`${tool.name}(opt_0!: string`)))
    assert.ok(payload.custom_prompt.includes('PREF_TAIL_MARKER'), 'userPrefs tail must survive without clipping')
  } finally { await server.close() }
})

test('jsonMode degrades to compact when JSON-escaped wire bytes exceed SYSTEM_PROMPT_RESERVE even if raw UTF-8 fits', async () => {
  const properties = Object.fromEntries(Array.from({ length: 18 }, (_, index) => [`param_${index}`, { type: 'string' }]))
  const tools = Array.from({ length: 46 }, (_, index) => ({ name: `mcp__wire__tool_${index}`, description: 'Run a helper action', parameters: { type: 'object', properties, required: ['param_0'] } }))
  const rawFull = buildHonestJsonPrompt(tools, '', [], { prefsBudget: 0 })
  assert.ok(byteLen(rawFull) <= 32 * 1024, 'precondition: raw UTF-8 prompt fits within 32KB')
  assert.ok(byteLen(JSON.stringify(rawFull)) - 2 > 32 * 1024, 'precondition: JSON-escaped prompt exceeds 32KB')
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'user', content: 'Q'.repeat(28 * 1024) }] },
      options: { toolConvention: 'json' }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'))
    assert.ok(tools.every(tool => payload.custom_prompt.includes(`${tool.name}(param_0!: string`)), 'no tail tools clipped by setInstructions')
  } finally { await server.close() }
})

test('jsonMode recomputes prefsBudget after compact fallback so freed reserve keeps >12KB userPrefs intact', async () => {
  const properties = Object.fromEntries(Array.from({ length: 14 }, (_, index) => [`arg_${index}`, { type: 'string' }]))
  const tools = Array.from({ length: 50 }, (_, index) => ({ name: `mcp__reclaim__tool_${index}`, description: 'helper', parameters: { type: 'object', properties, required: ['arg_0'] } }))
  const prefs = `<user_instructions>\n${'P'.repeat(14 * 1024)}\nRECLAIMED_TAIL_MARKER\n</user_instructions>`
  const server = await startFakeQuick({ script: smallAnswerScript })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', stream: true, tools, messages: [{ role: 'system', content: prefs }, { role: 'user', content: 'inspect' }] },
      options: { toolConvention: 'json', identity: 'compact-reclaim-acct', log: () => {} }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const full = (await readSse(response)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'))
    assert.ok(payload.custom_prompt.includes('RECLAIMED_TAIL_MARKER'), 'userPrefs > 12KB survives using space freed by compact')
    assert.ok(full.includes('工具定义已精简'), 'tools trim category reported')
    assert.ok(!full.includes('系统提示词末尾裁掉约'), 'no false system clip note when reclaimed budget fits full userPrefs')
  } finally { await server.close() }
})

test('jsonMode bounds bonus prefsBudget by escapedBytes so heavy-escape userPrefs do not falsely degrade small toolsets', async () => {
  const tools = [fnTool('Read')]
  const heavyPrefs = `<user_instructions>\n${'"quoted_rule"\n'.repeat(3000)}</user_instructions>`
  const server = await startFakeQuick({ script: smallAnswerScript })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', stream: true, tools, messages: [{ role: 'system', content: heavyPrefs }, { role: 'user', content: 'hi' }] },
      options: { toolConvention: 'json', identity: 'heavy-escape-prefs-acct', log: () => {} }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const full = (await readSse(response)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(!payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'), 'small toolset must stay in full schema mode')
    assert.ok(!full.includes('工具定义已精简'), 'must not report tools trimmed')
    assert.ok(full.includes('系统提示词末尾裁掉约'), 'oversized userPrefs clip is still reported')
  } finally { await server.close() }
})

test('jsonMode reports system clip note when even compact tool list is clipped by setInstructions without userPrefs', async () => {
  const properties = Object.fromEntries(Array.from({ length: 20 }, (_, index) => [`field_${index}`, { type: 'string' }]))
  const tools = Array.from({ length: 140 }, (_, index) => ({ name: `mcp__huge__tool_${index}`, description: 'A tool with many parameters', parameters: { type: 'object', properties, required: ['field_0'] } }))
  const server = await startFakeQuick({ script: smallAnswerScript })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', stream: true, tools, messages: [{ role: 'user', content: 'H'.repeat(24 * 1024) }] },
      options: { toolConvention: 'json', identity: 'huge-compact-clip-acct', log: () => {} }, outpostMgr: fakeMgr(server),
    })
    assert.equal(response.status, 200)
    const full = (await readSse(response)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    const { payload, threadId } = server.state.userMessages.at(-1)
    assert.ok(frameBytes(threadId, payload) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(payload.custom_prompt.includes('Parameter markers: ! required, ? optional.'))
    assert.ok(full.includes('工具定义已精简'), 'tools category reported')
    assert.ok(full.includes('系统提示词末尾裁掉约'), 'setInstructions clip is reported even without userPrefs')
  } finally { await server.close() }
})

test('splitContext preserves escaped tool results without exposing acknowledgements in SSE', async () => {
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const content = '汉🌏"\\\n'.repeat(15000)
    const response = await handleChatCompletions({
      body: { model: 'smart', stream: true, tools: [{ type: 'function', function: { name: 'read', parameters: { type: 'object' } } }], messages: [
        { role: 'tool', name: 'read', tool_call_id: 'abc', content },
        { role: 'user', content: 'check' },
      ] },
      outpostMgr: fakeMgr(server), options: { splitContext: true },
    })
    assert.equal(response.status, 200)
    assert.doesNotMatch(await response.text(), /STORED-|middle truncated/)
    const frames = server.state.userMessages.map(message => message.payload)
    assert.ok(frames.length > 1)
    for (const frame of frames) assert.ok(frameBytes(frame.thread_id, frame) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(frames.map(frame => frame.text.replace(/^.*?\n/, '').replace(/\nReply only with STORED-\d+$/, '')).join('').includes(content))
  } finally { await server.close() }
})

test('splitContext propagates fragment and final-turn failures before streaming headers', async () => {
  for (const [event, status, final] of [
    [{ type: 'error', code: 'usage_limit' }, 429],
    [{ type: 'guardrail_blocked', payload: { code: 'usage_limit' } }, 429],
    [{ type: 'guardrail_blocked' }, 400],
    [{ type: 'error', payload: { message: 'That content did not pass our automated check.' } }, 400],
    [{ type: 'guardrail_blocked' }, 400, true],
    [{ type: 'tool_start' }, 502],
    [{ type: 'turn_aborted' }, 499],
    [{ type: 'stream_ended' }, 502],
    [{ type: 'message_complete', payload: { text: 'unexpected' } }, 502],
    [{ type: 'error', payload: { code: 'usage_limit' } }, 429, true],
  ]) {
    const server = await startFakeQuick({ script: payload =>
      final && payload.text.startsWith('Input fragment') ? acknowledge(payload) : [event] })
    try {
      const response = await handleChatCompletions({
        outpostMgr: fakeMgr(server), options: { splitContext: true, identity: crypto.randomUUID(), idleTimeoutMs: 1500 },
        body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'x'.repeat(90000) }] },
      })
      assert.equal(response.status, status)
      assert.equal(server.state.userMessages.length, final ? 2 : 1)
    } finally { await server.close() }
  }
})

test('splitContext rebuilds an expired thread once but never replays an acknowledged part', async () => {
  for (const stale of [true, false]) {
    let attempts = 0
    const server = await startFakeQuick({ script(payload) {
      if (++attempts === (stale ? 2 : 3)) return [{ type: 'error', payload: { message: 'expired' } }]
      return acknowledge(payload)
    } })
    try {
      const sessions = createSessionStore()
      const messages = [{ role: 'user', content: 'opening' }]
      const send = () => handleChatCompletions({
        sessions, body: { messages, model: 'smart' }, options: { splitContext: true, sessionKey: 'test' }, outpostMgr: fakeMgr(server),
      })
      messages.push((await (await send()).json()).choices[0].message, { role: 'user', content: 'x'.repeat(90000) })
      assert.equal((await send()).status, stale ? 200 : 502)
      const sent = server.state.userMessages
      assert.equal(sent.length, stale ? 4 : 3)
      assert.equal(sent[0].threadId, sent[1].threadId)
      if (stale) {
        assert.notEqual(sent[1].threadId, sent[2].threadId)
        assert.ok(sent[2].payload.text.includes('opening'))
      } else {
        assert.equal(sessions.size, 0)
      }
    } finally { await server.close() }
  }
})

test('hybrid: clipArchive + splitContext rebuilds a long conversation in one frame by archiving older history', async () => {
  const clipRoot = mkdtempSync(path.join(tmpdir(), 'quick-hybrid-rebuild-short-'))
  const prevDir = process.env.MAGPIE_QUICK_CLIP_DIR
  process.env.MAGPIE_QUICK_CLIP_DIR = clipRoot
  let attempts = 0
  const server = await startFakeQuick({ script(payload) {
    if (++attempts === 2) return [{ type: 'error', payload: { message: 'expired' } }]
    return acknowledge(payload)
  } })
  try {
    const sessions = createSessionStore()
    const messages = [
      { role: 'user', content: 'opening' },
      ...Array.from({ length: 18 }, (_, i) => ({ role: 'assistant', content: `step ${i}: ` + 'M'.repeat(4000) })),
    ]
    const send = () => handleChatCompletions({
      sessions, body: { messages, model: 'smart' },
      options: { splitContext: true, clipArchive: true, sessionKey: 'test-hybrid-rebuild-short' }, outpostMgr: fakeMgr(server),
    })
    const first = await send()
    assert.equal(first.status, 200)
    messages.push((await first.json()).choices[0].message, { role: 'user', content: 'continue briefly' })
    const second = await send()
    assert.equal(second.status, 200)
    const sent = server.state.userMessages
    assert.equal(sent[0].threadId, sent[1].threadId, 'failed attempt runs on the original thread')
    assert.notEqual(sent[1].threadId, sent[2].threadId, 'rebuild lands on a fresh thread id')
    const rebuilt = sent.slice(2).map((m) => m.payload)
    assert.equal(rebuilt.length, 1, 'rebuild must archive older history into one frame instead of emitting STORED-N ack rounds')
    assert.ok(frameBytes(rebuilt[0].thread_id, rebuilt[0]) <= UPSTREAM_TEXT_LIMIT)
    assert.match(rebuilt[0].text, /earlier message\(s\) omitted for transport size|Full text on disk:/)
    assert.ok(rebuilt[0].text.includes('continue briefly'))
    const files = readdirSync(path.join(clipRoot, 'threads')).filter((f) => f.endsWith('.md'))
    assert.ok(files.length > 0, 'dropped older history must be archived to disk on rebuild')
    const archived = files.map((f) => readFileSync(path.join(clipRoot, 'threads', f), 'utf8')).join('')
    assert.ok(archived.includes('M'.repeat(4000)))
  } finally {
    await server.close()
    if (prevDir === undefined) delete process.env.MAGPIE_QUICK_CLIP_DIR
    else process.env.MAGPIE_QUICK_CLIP_DIR = prevDir
    rmSync(clipRoot, { recursive: true, force: true })
  }
})

test('hybrid: clipArchive + splitContext archives older history and fragments an oversized latest turn on rebuild', async () => {
  const clipRoot = mkdtempSync(path.join(tmpdir(), 'quick-hybrid-retry-'))
  const prevDir = process.env.MAGPIE_QUICK_CLIP_DIR
  process.env.MAGPIE_QUICK_CLIP_DIR = clipRoot
  let attempts = 0
  const server = await startFakeQuick({ script(payload) {
    if (++attempts === 2) return [{ type: 'error', payload: { message: 'expired' } }]
    return acknowledge(payload)
  } })
  try {
    const sessions = createSessionStore()
    const messages = [
      { role: 'user', content: 'opening' },
      ...Array.from({ length: 15 }, (_, i) => ({ role: 'assistant', content: `step ${i}: ` + 'D'.repeat(4000) })),
    ]
    const send = () => handleChatCompletions({
      sessions, body: { messages, model: 'smart' },
      options: { splitContext: true, clipArchive: true, sessionKey: 'test-hybrid-retry' }, outpostMgr: fakeMgr(server),
    })
    const first = await send()
    assert.equal(first.status, 200)
    messages.push((await first.json()).choices[0].message, { role: 'user', content: 'F'.repeat(90000) })
    const second = await send()
    assert.equal(second.status, 200)
    const sent = server.state.userMessages
    assert.equal(sent[0].threadId, sent[1].threadId, 'failed attempt runs on the original thread')
    assert.notEqual(sent[1].threadId, sent[2].threadId, 'rebuild lands on a fresh thread id')
    const rebuilt = sent.slice(2).map((m) => m.payload)
    assert.ok(rebuilt.length > 1, 'rebuilt oversized latest turn must fragment via STORED-N')
    for (const frame of rebuilt) assert.ok(frameBytes(frame.thread_id, frame) <= UPSTREAM_TEXT_LIMIT)
    const joined = rebuilt.map((f) => f.text).join('')
    assert.match(joined, /earlier message\(s\) omitted for transport size|Full text on disk:/)
    assert.ok(joined.includes('F'.repeat(200)), 'oversized latest turn reaches the model whole across fragments')
    const files = readdirSync(path.join(clipRoot, 'threads')).filter((f) => f.endsWith('.md'))
    assert.ok(files.length > 0, 'dropped older history must be archived to disk on rebuild')
    const archived = files.map((f) => readFileSync(path.join(clipRoot, 'threads', f), 'utf8')).join('')
    assert.ok(archived.includes('D'.repeat(4000)))
  } finally {
    await server.close()
    if (prevDir === undefined) delete process.env.MAGPIE_QUICK_CLIP_DIR
    else process.env.MAGPIE_QUICK_CLIP_DIR = prevDir
    rmSync(clipRoot, { recursive: true, force: true })
  }
})

test('splitContext budgets escaped system instructions before tools and images', async () => {
  const system = '"'.repeat(23040)
  const tools = Array.from({ length: 24 }, (_, index) => ({
    type: 'function', function: { name: `tool_${index}`, description: 'z'.repeat(620), parameters: { type: 'object', properties: {} } },
  }))
  for (const image of [false, true]) {
    const content = [{ type: 'text', text: 'hello' }]
    if (image) content.push({ type: 'image_url', image_url: { url: 'data:image/png;base64,' + 'A'.repeat(18432) } })
    const result = await handleChatCompletions({
      body: { model: 'smart', tools: image ? [] : tools, messages: [{ role: 'system', content: system }, { role: 'user', content }] },
      outpostMgr: directMgr(fake), options: { toolConvention: 'tag', splitContext: true, fetchImpl: uploadFetch([]) },
    })
    assert.equal(result.status, 200)
    const frame = fake.state.userMessages.at(-1).payload
    assert.ok(frame.custom_prompt.endsWith(system))
    assert.ok(image ? frame.attachments[0].path : frame.text.includes('tool_23'))
    assert.ok(frameBytes(frame.thread_id, frame) <= UPSTREAM_TEXT_LIMIT)
  }
})

test('splitContext downgrades STORED-N priming frames to agent_mode fast while the final frame keeps the caller\'s mode', async () => {
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'x'.repeat(90000) }] },
      outpostMgr: fakeMgr(server), options: { splitContext: true },
    })
    assert.equal(response.status, 200)
    const frames = server.state.userMessages.map(m => m.payload)
    assert.ok(frames.length > 1)
    for (const frame of frames.slice(0, -1)) assert.equal(frame.agent_mode, 'fast')
    assert.equal(frames.at(-1).agent_mode, 'smart')
  } finally { await server.close() }
})

test('splitContext keeps priming frames on the caller\'s agent_mode when primeFastMode is false', async () => {
  const server = await startFakeQuick({ script: acknowledge })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'x'.repeat(90000) }] },
      outpostMgr: fakeMgr(server), options: { splitContext: true, primeFastMode: false },
    })
    assert.equal(response.status, 200)
    const frames = server.state.userMessages.map(m => m.payload)
    assert.ok(frames.length > 1)
    for (const frame of frames) assert.equal(frame.agent_mode, 'smart')
  } finally { await server.close() }
})

test('usage carries Quick cost, context window and resolved model', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'ok' } },
      { type: 'turn_usage', payload: { input_tokens: 10, output_tokens: 2, cache_write_tokens: 5, cost_usd: 0.0123, context_window: 1000000, resolved_model_id: 'us.anthropic.claude-opus-5-5' } },
      { type: 'message_complete', payload: { text: 'ok' } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'usage-acct' },
    })
    const json = await res.json()
    assert.equal(json.usage.prompt_tokens, 15)
    assert.equal(json.usage.cost, 0.0123)
    assert.equal(json.usage.context_window, 1000000)
    assert.equal(json.usage.resolved_model_id, 'us.anthropic.claude-opus-5-5')
  } finally {
    await f.close()
  }
})

// ---------- cloud image upload (direct backends) ----------

const j = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { 'content-type': 'application/json' } })

/** fetchImpl stub for the three upload endpoints; records calls. */
function uploadFetch(calls, { failUpload = false } = {}) {
  return async (url, init = {}) => {
    const u = String(url)
    calls.push({ url: u, init })
    if (u.includes('upload-attachment')) {
      return failUpload ? j({ error: 'boom' }, 500) : j({ attachmentId: 'att-9' })
    }
    if (u.includes('attachment-dlp-status')) return j({ dlpJobStatus: 'COMPLETED', policyAction: 'ALLOW' })
    if (u.includes('qbs-event')) {
      return j({ eventResponse: { invokeAgentResponse: { api_response: { status: 200, body: { path: '/data/x/attached_files/image-1.png' } } } } })
    }
    return j({ error: `unexpected ${u}` }, 404)
  }
}

function directMgr(fake, session = {}) {
  return {
    ensure: async () => ({
      direct: true,
      outpostId: async () => '',
      session: async () => ({
        ws_host: fake.wsHost, id_token: 'tok', tenant_url: '',
        usable_until: Math.floor(Date.now() / 1000) + 600, ...session,
      }),
    }),
  }
}

const bigImageMsg = (bytes = 150 * 1024, text = 'what is in this image?') => ({
  role: 'user',
  content: [
    { type: 'text', text },
    { type: 'image_url', image_url: { url: `data:image/png;base64,${Buffer.alloc(bytes, 5).toString('base64')}` } },
  ],
})

test('direct backend uploads a large image and sends the workspace path', async () => {
  const f = await startFakeQuick({})
  const calls = []
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [bigImageMsg()] },
      outpostMgr: directMgr(f),
      options: { toolConvention: 'tag', identity: 'upload-acct', fetchImpl: uploadFetch(calls), log: () => {} },
    })
    assert.equal(res.status, 200)
    await res.json()
    const p = f.state.userMessages.at(-1).payload
    assert.equal(p.attachments.length, 1)
    const a = p.attachments[0]
    assert.equal(a.type, 'image')
    assert.equal(a.name, 'image-1.png')
    assert.equal(a.path, '/data/x/attached_files/image-1.png')
    assert.equal(a.attachmentId, 'att-9')
    assert.equal(a.data, undefined, 'uploaded entries carry no inline data')
    assert.equal(a.size, 150 * 1024)
    assert.match(a.contentSha256, /^[0-9a-f]{64}$/)
    // the ~200 KB base64 did not eat the text budget: the question survives whole
    assert.ok(p.text.includes('what is in this image?'))
    assert.ok(!p.text.includes('not delivered'))

    // upload ran against the ws_host-derived base (ws:// → http://)
    assert.equal(calls.length, 3)
    assert.ok(calls[0].url.startsWith(`http://${new URL(f.wsHost).host}/integration/quick-work/upload-attachment?`), calls[0].url)
    const evt = JSON.parse(calls[2].init.body)
    assert.equal(evt.eventBody.invokeAgent.path, `files/upload/${f.state.userMessages.at(-1).threadId}`)
    assert.ok(evt.eventBody.invokeAgent.outpostId)
  } finally {
    await f.close()
  }
})

test('failed image upload still answers 200 with a not-delivered note', async () => {
  const f = await startFakeQuick({})
  const calls = []
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [bigImageMsg()] },
      outpostMgr: directMgr(f),
      options: { toolConvention: 'tag', identity: 'upload-fail-acct', fetchImpl: uploadFetch(calls, { failUpload: true }), log: () => {} },
    })
    assert.equal(res.status, 200)
    await res.json()
    const p = f.state.userMessages.at(-1).payload
    assert.equal(p.attachments, undefined)
    assert.ok(p.text.includes('1 image(s) not delivered'), p.text.slice(-200))
    assert.equal(calls.length, 1, 'only the upload attempt ran')
  } finally {
    await f.close()
  }
})

test('local outpost uploads large images too', async () => {
  const f = await startFakeQuick({})
  const calls = []
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o-local',
        session: async () => ({ ws_host: f.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [bigImageMsg()] },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'outpost-upload-acct', fetchImpl: uploadFetch(calls), log: () => {} },
    })
    assert.equal(res.status, 200)
    await res.json()
    const p = f.state.userMessages.at(-1).payload
    assert.ok(calls.some((c) => c.url.includes('upload-attachment')), 'outpost session uploads through the cloud API')
    assert.ok(!p.text.includes('not delivered'), p.text.slice(-200))
  } finally {
    await f.close()
  }
})

test('usage across agentic steps reports the latest prompt, not the sum', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'step one ' } },
      { type: 'turn_usage', payload: { input_tokens: 1000, cache_read_tokens: 70000, output_tokens: 40 } },
      { type: 'text_delta', payload: { delta: 'step two' } },
      { type: 'turn_usage', payload: { input_tokens: 1200, cache_read_tokens: 71000, output_tokens: 60 } },
      { type: 'message_complete', payload: { text: 'step one step two' } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'steps-acct' },
    })
    const { usage } = await res.json()
    assert.equal(usage.prompt_tokens, 72200, 'latest step context, not 1000+70000+1200+71000')
    assert.equal(usage.prompt_tokens_details.cached_tokens, 71000)
    assert.equal(usage.completion_tokens, 100, 'completions accumulate')
    assert.equal(usage.total_tokens, 72300)
  } finally {
    await f.close()
  }
})

// ---------- early headers / Quick tool notes / idle watchdog ----------

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

test('Quick content rejections never resend a reused thread', async () => {
  for (const event of [
    { type: 'guardrail_blocked', payload: { reason: 'blocked' } },
    { type: 'error', message: 'That content did not pass our automated check. Try asking again.' },
    { type: 'error', payload: { error: { message: 'That content did not pass our automated check.' } } },
    { type: 'message_complete', payload: { text: 'That content did not pass our automated check. Try asking again - a small rephrase usually helps.' } },
    { type: 'text_delta', payload: { delta: 'That content did not pass our automated check.' } },
  ]) {
    let first = true
    const server = await startFakeQuick({ script(payload) {
      if (!first) return [event, { type: 'message_complete', payload: {} }]
      first = false
      return defaultScript(payload)
    } })
    try {
      const sessions = createSessionStore()
      const messages = [{ role: 'user', content: 'opening' }]
      const send = stream => handleChatCompletions({
        sessions, body: { messages, model: 'smart', stream }, outpostMgr: fakeMgr(server),
      })
      messages.push((await (await send(false)).json()).choices[0].message, { role: 'user', content: 'second' })
      const response = await send(true)
      assert.equal(server.state.userMessages.length, 2)
      assert.equal(server.state.userMessages[0].threadId, server.state.userMessages[1].threadId)
      assert.equal(response.status, 400)
      assert.equal((await response.json()).error.type, 'content_filter')
    } finally { await server.close() }
  }
})

test('Quick late content rejection is a stream error without a success finish', async () => {
  const server = await startFakeQuick({ script: () => [
    { type: 'text_delta', payload: { delta: 'partial' } },
    { type: 'guardrail_blocked', payload: { message: 'blocked' } },
  ] })
  try {
    const response = await handleChatCompletions({
      outpostMgr: fakeMgr(server), body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'test' }] },
    })
    const events = await readSse(response)
    assert.deepEqual(events.at(-2).error, { message: 'blocked', type: 'content_filter', code: 400 })
    assert.equal(events.some(event => event.choices?.[0].finish_reason), false)
    assert.equal(events.at(-1).done, true)
  } finally { await server.close() }
})

test('delayed rejection after the header deadline and quoted text', async () => {
  const phrase = 'That content did not pass our automated check.'
  for (const suffix of ['', ' This sentence is an example.']) {
    const server = await startFakeQuick({ script: async () => {
      await new Promise(resolve => setTimeout(resolve, 55))
      return [
        { type: 'text_delta', payload: { delta: phrase.slice(0, 12) } },
        { type: 'text_delta', payload: { delta: phrase.slice(12) + suffix } },
        { type: 'message_complete', payload: {} },
      ]
    } })
    try {
      const response = await handleChatCompletions({
        body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'test' }] },
        options: { headerWaitMs: 15 }, outpostMgr: fakeMgr(server),
      })
      assert.equal(response.status, 200)
      const events = await readSse(response)
      if (suffix) assert.equal(events.find(event => event.choices?.[0].delta.content)?.choices[0].delta.content, phrase + suffix)
      else {
        assert.equal(events.at(-2).error.type, 'content_filter')
        assert.equal(events.some(event => event.choices?.[0].finish_reason), false)
      }
    } finally { await server.close() }
  }
})

test('streaming returns headers after headerWaitMs even while Quick is silent', async () => {
  let emitted = false
  const f = await startFakeQuick({
    script: async (p) => {
      await sleep(600)
      emitted = true
      return defaultScript(p)
    },
  })
  try {
    const t0 = Date.now()
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'hdr-acct', headerWaitMs: 100, idleTimeoutMs: 10_000 },
    })
    const headerMs = Date.now() - t0
    assert.equal(res.status, 200)
    assert.ok(headerMs < 500, `headers took ${headerMs}ms — must not wait for first output`)
    assert.equal(emitted, false, 'response returned before Quick produced any event')
    const events = await readSse(res)
    const text = events.map((e) => e.choices?.[0]?.delta?.content ?? '').join('')
    assert.ok(text.includes('echo:'), 'stream still carries the late text')
    assert.equal(events.at(-1).done, true)
  } finally {
    await f.close()
  }
})

test('an error event before headerWaitMs still fails with an HTTP status', async () => {
  const f = await startFakeQuick({
    script: () => [{ type: 'error', payload: { message: 'pre-header boom' } }],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'hdr-err-acct', headerWaitMs: 5_000 },
    })
    assert.equal(res.status, 502)
    const j = await res.json()
    assert.match(j.error.message, /boom/)
  } finally {
    await f.close()
  }
})

for (const stream of [false, true]) {
  test(`server turn_aborted after partial output fails without replay (stream=${stream})`, async () => {
    const server = await startFakeQuick({
      script: payload => server.state.userMessages.length === 1 ? defaultScript(payload) : [
        { type: 'text_delta', payload: { delta: 'partial' } },
        { type: 'turn_aborted' },
      ],
    })
    try {
      const sessions = createSessionStore()
      const messages = [{ role: 'user', content: 'first' }]
      const send = streaming => handleChatCompletions({
        body: { model: 'smart', messages, stream: streaming }, sessions, outpostMgr: fakeMgr(server),
      })
      const first = await (await send(false)).json()
      messages.push(first.choices[0].message, { role: 'user', content: 'second' })
      const response = await send(stream)
      if (stream) {
        assert.equal(response.status, 200)
        const events = await readSse(response)
        assert.ok(events.some(event => event.choices?.[0].delta.content === 'partial'))
        assert.equal(events.at(-2).error?.code, 502)
        assert.match(events.at(-2).error.message, /turn_aborted/)
        assert.ok(events.at(-1).done)
        assert.ok(!events.some(event => event.choices?.[0].finish_reason))
      } else {
        assert.equal(response.status, 502)
        assert.match((await response.json()).error.message, /turn_aborted/)
      }
      const sent = server.state.userMessages
      assert.equal(sent.length, 2)
      assert.equal(sent[1].threadId, sent[0].threadId)
      assert.equal(server.state.stopGenerations.length, 0)
    } finally { await server.close() }
  })
}

test('tool_start surfaces as [Quick: name] reasoning; showQuickTools:false hides it', async () => {
  const f = await startFakeQuick({
    script: (p) => [
      { type: 'tool_start', payload: { tool_name: 'generate_image' } },
      { type: 'text_delta', payload: { delta: 'image done' } },
      { type: 'message_complete', payload: { text: 'image done' } },
    ],
  })
  try {
    const body = { model: 'fast', messages: [{ role: 'user', content: 'make an image' }] }
    const res = await handleChatCompletions({ body, outpostMgr: fakeMgr(f), options: { toolConvention: 'tag', identity: 'qt-acct' } })
    assert.equal(res.status, 200)
    const j = await res.json()
    assert.match(j.choices[0].message.reasoning_content ?? '', /\[Quick: generate_image\]/)

    const res2 = await handleChatCompletions({ body, outpostMgr: fakeMgr(f), options: { toolConvention: 'tag', identity: 'qt-acct', showQuickTools: false } })
    const j2 = await res2.json()
    assert.ok(!j2.choices[0].message.reasoning_content?.includes('[Quick:'), 'showQuickTools:false must hide tool notes')
  } finally {
    await f.close()
  }
})

test('idle watchdog aborts a silent turn, sends stop_generation, never retries', async () => {
  let calls = 0
  const f = await startFakeQuick({
    script: (p) => (++calls === 1 ? defaultScript(p) : []),
  })
  const sessions = createSessionStore()
  try {
    const u1 = { role: 'user', content: 'first' }
    const r1 = await handleChatCompletions({
      body: { model: 'fast', messages: [u1] },
      outpostMgr: fakeMgr(f), sessions,
      options: { toolConvention: 'tag', identity: 'wd-acct', idleTimeoutMs: 10_000 },
    })
    assert.equal(r1.status, 200)
    const rep1 = (await r1.json()).choices[0].message.content

    const t0 = Date.now()
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [u1, { role: 'assistant', content: rep1 }, { role: 'user', content: 'second' }] },
      outpostMgr: fakeMgr(f), sessions,
      options: { toolConvention: 'tag', identity: 'wd-acct', idleTimeoutMs: 200 },
    })
    const elapsed = Date.now() - t0
    assert.equal(res.status, 503)
    const j = await res.json()
    assert.match(j.error.message, /idleTimeoutMs|没有进展/)
    assert.ok(elapsed < 5_000, `watchdog took ${elapsed}ms`)
    assert.equal(f.state.userMessages.length, 2, 'timeout must not trigger the stale-thread retry')
    await sleep(150) // stop_generation rides the WS back to the fake
    assert.equal(f.state.stopGenerations.length, 1)
    assert.equal(f.state.stopGenerations[0].thread_id, f.state.userMessages[1].threadId)
  } finally {
    await f.close()
  }
})

test('cancelling a silent SSE response stops generation', { timeout: 5000 }, async () => {
  const started = Promise.withResolvers()
  const server = await startFakeQuick({ script: () => { started.resolve(); return [] } })
  try {
    const response = await handleChatCompletions({
      body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'wait' }] },
      options: { headerWaitMs: 40, idleTimeoutMs: 5000 }, outpostMgr: fakeMgr(server),
    })
    await started.promise
    await response.body.cancel()
    for (let attempt = 0; attempt < 30 && !server.state.stopGenerations.length; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 10))
    }
    assert.equal(server.state.stopGenerations.length, 1)
  } finally { await server.close() }
})

test('the Magpie fetch adapter honors the Request abort signal', async () => {
  const { _internal } = await import('../index.mjs')
  const server = await startFakeQuick({})
  try {
    const send = _internal.makeFetch(fakeMgr(server), {})
    const response = await send(new Request('http://localhost/v1/chat/completions', {
      method: 'POST', signal: AbortSignal.abort(),
      body: JSON.stringify({ model: 'smart', messages: [{ role: 'user', content: 'cancelled' }] }),
    }))
    assert.equal(response.status, 499)
    assert.equal(server.state.userMessages.length, 0)
  } finally { await server.close() }
})

test('client abort during silence ends the turn promptly and sends stop_generation', async () => {
  const f = await startFakeQuick({ script: () => [] })
  const ac = new AbortController()
  try {
    const p = handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'abort-acct', idleTimeoutMs: 60_000 },
      signal: ac.signal,
    })
    await sleep(200) // let the turn start and go silent
    const t0 = Date.now()
    ac.abort()
    const res = await p
    assert.ok(Date.now() - t0 < 5_000, 'abort should end the turn promptly')
    assert.equal(res.status, 499)
    assert.equal(f.state.userMessages.length, 1)
    await sleep(150) // stop_generation rides the WS back to the fake
    assert.equal(f.state.stopGenerations.length, 1)
    assert.equal(f.state.stopGenerations[0].thread_id, f.state.userMessages[0].threadId)
  } finally {
    ac.abort()
    await f.close()
  }
})

// ---------- native client-tool salvage ----------

const fnTool = (name) => ({
  type: 'function',
  function: { name, description: `${name} tool`, parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } } } },
})

/** Verified live shape: tool_start → tool_progress → tool_arguments → turn_usage → tool_result → rewrite step. */
const nativeWriteSeq = () => [
  { type: 'tool_start', payload: { tool_name: 'Write', tool_id: 'tw1', arguments: {} } },
  { type: 'tool_progress', payload: { tool_id: 'tw1', input_delta: '{"file_path"' } },
  { type: 'tool_arguments', payload: { tool_id: 'tw1', tool_name: 'Write', arguments: { file_path: 'pelican.html', content: '<html>pelican</html>' } } },
  { type: 'turn_usage', payload: { input_tokens: 100, output_tokens: 50 } },
  // everything below must be ignored once the salvage stop fires:
  { type: 'tool_result', payload: { tool_id: 'tw1', tool_name: 'Write', error: 'Unknown tool: Write' } },
  { type: 'text_delta', payload: { delta: 'rewritten <tool_call>{"name":"Write","arguments":{"file_path":"pelican.html","content":"<html>pelican</html>"}}</tool_call>' } },
  { type: 'message_complete', payload: { text: 'rewritten' } },
]

test('native client call is salvaged as a tool_call; rewrite is cut and Quick is stopped (non-stream)', async () => {
  const f = await startFakeQuick({ script: nativeWriteSeq })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'write a file' }], tools: [fnTool('Write')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-acct' },
    })
    assert.equal(res.status, 200)
    const j = await res.json()
    assert.equal(j.choices[0].finish_reason, 'tool_calls')
    const msg = j.choices[0].message
    assert.equal(msg.tool_calls.length, 1)
    assert.equal(msg.tool_calls[0].function.name, 'Write')
    assert.deepEqual(JSON.parse(msg.tool_calls[0].function.arguments), { file_path: 'pelican.html', content: '<html>pelican</html>' })
    assert.ok(!msg.content.includes('rewritten'), 'rewrite text must not reach the client')
    assert.ok(!msg.reasoning_content?.includes('[Quick: Write]'), 'client-tool tool_start note is suppressed')
    await sleep(150)
    assert.equal(f.state.stopGenerations.length, 1)
    assert.equal(f.state.stopGenerations[0].thread_id, f.state.userMessages.at(-1).threadId)
  } finally {
    await f.close()
  }
})

test('native client call salvage works over streaming too', async () => {
  const f = await startFakeQuick({ script: nativeWriteSeq })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: [{ role: 'user', content: 'write a file' }], tools: [fnTool('Write')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-stream-acct' },
    })
    assert.equal(res.status, 200)
    const events = await readSse(res)
    const callChunks = events.filter((e) => e.choices?.[0]?.delta?.tool_calls)
    assert.equal(callChunks.length, 1)
    const tc = callChunks[0].choices[0].delta.tool_calls[0]
    assert.equal(tc.function.name, 'Write')
    assert.deepEqual(JSON.parse(tc.function.arguments), { file_path: 'pelican.html', content: '<html>pelican</html>' })
    const allText = events.map((e) => e.choices?.[0]?.delta?.content ?? e.choices?.[0]?.delta?.reasoning_content ?? '').join('')
    assert.ok(!allText.includes('rewritten'), 'rewrite text must not reach the stream')
    assert.ok(!allText.includes('[Quick: Write]'))
    assert.equal(events.at(-2).choices?.[0]?.finish_reason ?? events.at(-1).choices?.[0]?.finish_reason, 'tool_calls')
    await sleep(150)
    assert.equal(f.state.stopGenerations.length, 1)
    assert.equal(f.state.stopGenerations[0].thread_id, f.state.userMessages.at(-1).threadId)
  } finally {
    await f.close()
  }
})

test('two native client calls in one step both become tool_calls', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'tool_arguments', payload: { tool_id: 'a1', tool_name: 'Write', arguments: { file_path: 'a.txt', content: 'A' } } },
      { type: 'tool_arguments', payload: { tool_id: 'a2', tool_name: 'Read', arguments: { file_path: 'b.txt' } } },
      { type: 'turn_usage', payload: { input_tokens: 1, output_tokens: 2 } },
      { type: 'text_delta', payload: { delta: 'must not appear' } },
      { type: 'message_complete', payload: { text: 'must not appear' } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'do two things' }], tools: [fnTool('Write'), fnTool('Read')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-two-acct' },
    })
    const j = await res.json()
    assert.equal(j.choices[0].finish_reason, 'tool_calls')
    const calls = j.choices[0].message.tool_calls
    assert.equal(calls.length, 2)
    assert.equal(calls[0].function.name, 'Write')
    assert.deepEqual(JSON.parse(calls[0].function.arguments), { file_path: 'a.txt', content: 'A' })
    assert.equal(calls[1].function.name, 'Read')
    assert.deepEqual(JSON.parse(calls[1].function.arguments), { file_path: 'b.txt' })
    assert.ok(!j.choices[0].message.content.includes('must not appear'))
    await sleep(150)
    assert.equal(f.state.stopGenerations.length, 1)
  } finally {
    await f.close()
  }
})

test('native Quick tool (generate_image) is not salvaged and keeps its [Quick:] note', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'tool_start', payload: { tool_name: 'generate_image', tool_id: 'g1', arguments: {} } },
      { type: 'tool_arguments', payload: { tool_id: 'g1', tool_name: 'generate_image', arguments: { prompt: 'x' } } },
      { type: 'text_delta', payload: { delta: 'here is your image' } },
      { type: 'turn_usage', payload: { input_tokens: 1, output_tokens: 2 } },
      { type: 'message_complete', payload: { text: 'here is your image' } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'make an image' }], tools: [fnTool('Write')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-native-acct' },
    })
    const j = await res.json()
    assert.equal(j.choices[0].finish_reason, 'stop')
    assert.equal(j.choices[0].message.tool_calls, undefined)
    assert.match(j.choices[0].message.reasoning_content ?? '', /\[Quick: generate_image\]/)
    assert.ok(j.choices[0].message.content.includes('here is your image'))
    await sleep(150)
    assert.equal(f.state.stopGenerations.length, 0, 'no salvage → no stop_generation')
  } finally {
    await f.close()
  }
})

test('without client tools a native Write call is not converted', async () => {
  const f = await startFakeQuick({ script: nativeWriteSeq })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'write a file' }] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-notools-acct' },
    })
    const j = await res.json()
    assert.equal(j.choices[0].finish_reason, 'stop')
    assert.equal(j.choices[0].message.tool_calls, undefined)
    await sleep(150)
    assert.equal(f.state.stopGenerations.length, 0)
  } finally {
    await f.close()
  }
})

test('client-tool match is case-insensitive but emits the canonical spelling', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'tool_arguments', payload: { tool_id: 'x1', tool_name: 'write', arguments: { file_path: 'a.txt', content: 'B' } } },
      { type: 'turn_usage', payload: { input_tokens: 1, output_tokens: 2 } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'write' }], tools: [fnTool('Write')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'salvage-case-acct' },
    })
    const j = await res.json()
    assert.equal(j.choices[0].finish_reason, 'tool_calls')
    assert.equal(j.choices[0].message.tool_calls[0].function.name, 'Write')
  } finally {
    await f.close()
  }
})

// ---------- post-salvage history repair ----------

test('salvage accepts a stop acknowledgement but a new turn_aborted still retries before output', async () => {
  const server = await startFakeQuick({
    staleStop: 'turn_aborted',
    script: payload => {
      if (server.state.userMessages.length === 1) return nativeWriteSeq().slice(0, 4)
      if (server.state.userMessages.length === 2) return [{ type: 'turn_aborted', turn_message_id: payload.message_id }]
      return defaultScript(payload)
    },
  })
  try {
    const outpost = await fakeMgr(server).ensure()
    const sessions = createSessionStore()
    const messages = [{ role: 'user', content: 'write a file' }]
    const send = () => handleChatCompletions({
      body: { model: 'smart', messages, tools: [fnTool('Write')] },
      options: { toolConvention: 'tag', idleTimeoutMs: 1500 }, sessions, outpostMgr: { ensure: async () => outpost },
    })
    const first = await (await send()).json()
    const { message, finish_reason } = first.choices[0]
    assert.equal(finish_reason, 'tool_calls')
    assert.equal(message.tool_calls.length, 1)
    assert.equal(message.tool_calls[0].function.name, 'Write')
    messages.push(message, { role: 'tool', tool_call_id: message.tool_calls[0].id, content: 'file created' })
    const second = await send()
    assert.equal(second.status, 200)
    assert.match((await second.json()).choices[0].message.content, /echo:/)
    const sent = server.state.userMessages
    assert.equal(server.state.sessionConnects.length, 1)
    assert.equal(server.state.stopGenerations.length, 1)
    assert.equal(server.state.stopGenerations[0].thread_id, sent[0].threadId)
    assert.equal(sent.length, 3)
    assert.equal(sent[1].threadId, sent[0].threadId)
    assert.notEqual(sent[2].threadId, sent[0].threadId)
  } finally { await server.close() }
})

test('after a native salvage, the next reused turn restates the call once, before the tool result', async () => {
  // Turn 1 natively calls Write (salvage → stop_generation). Turns 2+ answer
  // slowly so the fake's stale terminal tail lands while turn 2 is silent —
  // the socket settle + terminal guard must carry it through.
  let calls = 0
  const f = await startFakeQuick({
    script: async (p) => {
      calls++
      if (calls === 1) return nativeWriteSeq()
      await sleep(200)
      return defaultScript(p)
    },
  })
  const mgr = fakeMgr(f) // one outpost → one QuickSocket across all turns
  const sessions = createSessionStore()
  const tools = [fnTool('Write')]
  const opts = { toolConvention: 'tag', identity: 'salvage-hist-acct' }
  const convo1 = [{ role: 'user', content: 'write a file' }]
  try {
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: convo1, tools }, outpostMgr: mgr, sessions, options: opts })
    assert.equal(r1.status, 200)
    const j1 = await r1.json()
    assert.equal(j1.choices[0].finish_reason, 'tool_calls')
    const call = j1.choices[0].message.tool_calls[0]
    assert.equal(call.function.name, 'Write')

    // Turn 2: client echoes the assistant tool_call + tool result + new user msg.
    const convo2 = [
      ...convo1,
      { role: 'assistant', content: j1.choices[0].message.content, tool_calls: j1.choices[0].message.tool_calls },
      { role: 'tool', tool_call_id: call.id, content: 'File created successfully at: pelican.html' },
      { role: 'user', content: 'is it done?' },
    ]
    const r2 = await handleChatCompletions({ body: { model: 'fast', messages: convo2, tools }, outpostMgr: mgr, sessions, options: opts })
    assert.equal(r2.status, 200)
    const j2 = await r2.json()
    const up2 = f.state.userMessages.at(-1)
    assert.equal(up2.threadId, f.state.userMessages.at(-2).threadId, 'follow-up must reuse the salvaged thread')
    const txt = up2.payload.text
    const li = txt.indexOf('interrupted after you called these tools')
    const ci = txt.indexOf('[called tool Write(')
    const ri = txt.indexOf(`[tool_result ${call.id}`) // reminder preamble also mentions [tool_result …]
    assert.ok(li !== -1, 'lead-in missing from reused turn')
    assert.ok(ci > li, 'rendered call must follow the lead-in')
    assert.ok(ri > ci, 'tool result must come after the re-stated call')
    assert.ok(txt.includes('"file_path":"pelican.html"'), 'native args must be rendered')
    assert.ok(txt.includes('File created successfully'), 'tool result must still be delivered')

    // Turn 3: the flag was consumed — nothing is re-stated.
    const convo3 = [
      ...convo2,
      { role: 'assistant', content: j2.choices[0].message.content },
      { role: 'user', content: 'anything else?' },
    ]
    const r3 = await handleChatCompletions({ body: { model: 'fast', messages: convo3, tools }, outpostMgr: mgr, sessions, options: opts })
    assert.equal(r3.status, 200)
    await r3.json()
    const up3 = f.state.userMessages.at(-1)
    assert.equal(up3.threadId, up2.threadId)
    assert.ok(!up3.payload.text.includes('interrupted after you called these tools'), 'prefix must not repeat on the third turn')
    assert.ok(!up3.payload.text.includes('[called tool Write('))
  } finally {
    await f.close()
  }
})

test('custom_prompt tells Quick not to emit Quick-app UI markup, but not for code', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'ok' } },
      { type: 'message_complete', payload: { text: 'ok' } },
    ],
  })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o-plain',
        session: async () => ({ ws_host: f.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const res = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'plain-acct' },
    })
    assert.equal(res.status, 200)
    const cp = f.state.userMessages.at(-1).payload.custom_prompt
    assert.ok(cp.includes(PLAIN_TEXT_NOTE))
    assert.match(cp, /<decision>/)
    assert.match(cp, /not code or file contents/)
    assert.ok(!cp.includes(TOOLS_STILL_APPLY), 'no tools, no tool nudge')
    assert.ok(!/plain text and Markdown only|artifacts/.test(cp), 'wording that made the model paste files instead of calling Write')
  } finally {
    await f.close()
  }
})

test('direct backend with a device id sends it as outpostId on the socket and the upload', async () => {
  const f = await startFakeQuick({})
  const calls = []
  const dev = '0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a'
  try {
    const mgr = directMgr(f)
    const base = await mgr.ensure()
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [bigImageMsg()] },
      outpostMgr: { ensure: async () => ({ ...base, outpostId: async () => dev }) },
      options: { toolConvention: 'tag', identity: 'dev-acct', fetchImpl: uploadFetch(calls), log: () => {} },
    })
    assert.equal(res.status, 200)
    await res.json()
    const sc = f.state.sessionConnects.at(-1)
    assert.equal(sc.outpostId, dev)
    const evt = JSON.parse(calls.find((c) => c.url.includes('qbs-event')).init.body)
    assert.equal(evt.eventBody.invokeAgent.outpostId, dev)
  } finally {
    await f.close()
  }
})

test('with client tools, custom_prompt keeps the model on its tools after the formatting note', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'text_delta', payload: { delta: 'ok' } },
      { type: 'message_complete', payload: { text: 'ok' } },
    ],
  })
  try {
    const mgr = {
      ensure: async () => ({
        outpostId: async () => 'o-plain-tools',
        session: async () => ({ ws_host: f.wsHost, id_token: 't', usable_until: Math.floor(Date.now() / 1000) + 600 }),
      }),
    }
    const tools = [{ type: 'function', function: { name: 'Write', parameters: { type: 'object', properties: {} } } }]
    const res = await handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'user', content: 'x' }] },
      outpostMgr: mgr,
      options: { toolConvention: 'tag', identity: 'plain-tools-acct' },
    })
    assert.equal(res.status, 200)
    const cp = f.state.userMessages.at(-1).payload.custom_prompt
    assert.ok(cp.includes(PLAIN_TEXT_NOTE))
    assert.ok(cp.indexOf(TOOLS_STILL_APPLY) < cp.indexOf(PLAIN_TEXT_NOTE), "tool nudge comes before the formatting note")
  } finally {
    await f.close()
  }
})

test('<sources> citations are stripped; a broken <tool_call> is reported and restated on the next reused turn', async () => {
  let calls = 0
  const f = await startFakeQuick({
    script: async (p) => {
      calls++
      if (calls === 1) {
        return [
          { type: 'text_delta', payload: { delta: 'Done.\n<sources> [x](mem://d5e9) </sou' } },
          { type: 'text_delta', payload: { delta: 'rces>\nNext. <tool_call>{"name":"Bash","arguments":{"command":"echo</tool_call>' } },
          { type: 'message_complete', payload: { text: '' } },
        ]
      }
      return defaultScript(p)
    },
  })
  const mgr = fakeMgr(f)
  const sessions = createSessionStore()
  const tools = [fnTool('Bash')]
  const opts = { toolConvention: 'tag', identity: 'dropped-call-acct' }
  const convo1 = [{ role: 'user', content: 'run it' }]
  try {
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: convo1, tools }, outpostMgr: mgr, sessions, options: opts })
    const j1 = await r1.json()
    const content = j1.choices[0].message.content
    assert.ok(!content.includes('<sources>') && !content.includes('mem://'), content)
    assert.match(content, /Done\./)
    // the broken call becomes a placeholder call so the client's loop keeps going
    assert.equal(j1.choices[0].finish_reason, 'tool_calls')
    const ph = j1.choices[0].message.tool_calls
    assert.equal(ph.length, 1)
    assert.equal(ph[0].function.name, INVALID_CALL_TOOL)
    assert.deepEqual(JSON.parse(ph[0].function.arguments), { tool: 'Bash', reason: 'invalid' })

    // client answers with its "no such tool" error, as Claude Code does
    const convo2 = [
      ...convo1,
      { role: 'assistant', content, tool_calls: ph },
      { role: 'tool', tool_call_id: ph[0].id, content: `Error: No such tool available: ${INVALID_CALL_TOOL}` },
    ]
    const r2 = await handleChatCompletions({ body: { model: 'fast', messages: convo2, tools }, outpostMgr: mgr, sessions, options: opts })
    await r2.json()
    const up2 = f.state.userMessages.at(-1)
    assert.equal(up2.threadId, f.state.userMessages.at(-2).threadId, 'reused thread')
    assert.match(up2.payload.text, /previous <tool_call> for Bash was not valid JSON, so the client never ran it/)
    assert.ok(up2.payload.text.indexOf('[Note:') < up2.payload.text.indexOf('No such tool available'), 'note precedes the placeholder error')
  } finally {
    await f.close()
  }
})

test('a reused turn cancelled by the client puts the thread back for the next request', async () => {
  let calls = 0
  const f = await startFakeQuick({
    script: (p) => {
      calls++
      return calls === 2 ? [] : defaultScript(p) // turn 2 goes silent until aborted
    },
  })
  const mgr = fakeMgr(f)
  const sessions = createSessionStore()
  const opts = { toolConvention: 'tag', identity: 'restore-acct', idleTimeoutMs: 60_000 }
  const u1 = { role: 'user', content: 'remember teal' }
  try {
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: [u1] }, outpostMgr: mgr, sessions, options: opts })
    const reply = (await r1.json()).choices[0].message.content
    const convo2 = [u1, { role: 'assistant', content: reply }, { role: 'user', content: 'what color?' }]

    const ac = new AbortController()
    const p2 = handleChatCompletions({ body: { model: 'fast', messages: convo2 }, outpostMgr: mgr, sessions, options: opts, signal: ac.signal })
    await sleep(200)
    ac.abort()
    assert.equal((await p2).status, 499)

    // client retries the same request: it must land on the original thread
    const r3 = await handleChatCompletions({ body: { model: 'fast', messages: convo2 }, outpostMgr: mgr, sessions, options: opts })
    assert.equal(r3.status, 200)
    await r3.json()
    const [t1, t2, t3] = f.state.userMessages.slice(-3)
    assert.equal(t2.threadId, t1.threadId)
    assert.equal(t3.threadId, t1.threadId, 'cancelled turn must not strand the thread')
    assert.equal(t3.payload.text, 'what color?')
  } finally {
    await f.close()
  }
})

test('a tool added mid-session or an effort change keeps the thread; only the new tool spec is sent', async () => {
  const f = await startFakeQuick({})
  const mgr = fakeMgr(f)
  const sessions = createSessionStore()
  const opts = { toolConvention: 'tag', identity: 'toolset-acct' }
  const u1 = { role: 'user', content: 'start' }
  try {
    const r1 = await handleChatCompletions({ body: { model: 'fast', reasoning_effort: 'high', tools: [fnTool('Read')], messages: [u1] }, outpostMgr: mgr, sessions, options: opts })
    const a1 = (await r1.json()).choices[0].message.content
    const convo2 = [u1, { role: 'assistant', content: a1 }, { role: 'user', content: 'next' }]
    // ToolSearch-style: a new tool appears, and the effort changes
    const r2 = await handleChatCompletions({ body: { model: 'fast', reasoning_effort: 'low', tools: [fnTool('Read'), fnTool('CronCreate')], messages: convo2 }, outpostMgr: mgr, sessions, options: opts })
    const a2 = (await r2.json()).choices[0].message.content
    const [t1, t2] = f.state.userMessages.slice(-2)
    assert.equal(t2.threadId, t1.threadId, 'toolset/effort change must not start a new thread')
    assert.match(t2.payload.text, /\[Client tool calling\][\s\S]*CronCreate/, 'full spec for the added tool')
    assert.ok(!/"name":"Read"|### Read|- Read:/.test(t2.payload.text.split('[Client tool calling — reminder]')[0]), 'no full spec re-sent for Read')
    assert.match(t2.payload.text, /reminder[\s\S]*Read, CronCreate/)

    // a third turn with the same tools sends only the reminder
    const convo3 = [...convo2, { role: 'assistant', content: a2 }, { role: 'user', content: 'again' }]
    const r3 = await handleChatCompletions({ body: { model: 'fast', tools: [fnTool('Read'), fnTool('CronCreate')], messages: convo3 }, outpostMgr: mgr, sessions, options: opts })
    await r3.json()
    const t3 = f.state.userMessages.at(-1)
    assert.equal(t3.threadId, t1.threadId)
    assert.ok(!t3.payload.text.includes('[Client tool calling]\n'), 'no full spec once every tool is known')
  } finally {
    await f.close()
  }
})

test('two native client calls in one step are both salvaged, even if the first result lands early', async () => {
  const f = await startFakeQuick({
    script: () => [
      { type: 'tool_start', payload: { tool_name: 'Edit', tool_id: 'e1', arguments: {} } },
      { type: 'tool_start', payload: { tool_name: 'Edit', tool_id: 'e2', arguments: {} } },
      { type: 'tool_arguments', payload: { tool_id: 'e1', tool_name: 'Edit', arguments: { file_path: 'a.txt', content: 'A' } } },
      // Quick rejects the first before the second's arguments arrive
      { type: 'tool_result', payload: { tool_id: 'e1', tool_name: 'Edit', error: 'Unknown tool: Edit' } },
      { type: 'tool_arguments', payload: { tool_id: 'e2', tool_name: 'Edit', arguments: { file_path: 'b.txt', content: 'B' } } },
      { type: 'tool_result', payload: { tool_id: 'e2', tool_name: 'Edit', error: 'Unknown tool: Edit' } },
      { type: 'text_delta', payload: { delta: 'rewritten as text' } },
      { type: 'message_complete', payload: { text: 'rewritten as text' } },
    ],
  })
  try {
    const res = await handleChatCompletions({
      body: { model: 'fast', messages: [{ role: 'user', content: 'edit both' }], tools: [fnTool('Edit')] },
      outpostMgr: fakeMgr(f),
      options: { toolConvention: 'tag', identity: 'multi-salvage-acct' },
    })
    const j = await res.json()
    const calls = j.choices[0].message.tool_calls.map((c) => JSON.parse(c.function.arguments).file_path)
    assert.deepEqual(calls, ['a.txt', 'b.txt'])
    assert.ok(!String(j.choices[0].message.content ?? '').includes('rewritten'), 'rewrite step is cut')
  } finally {
    await f.close()
  }
})

test('session-key fallback does not splice one subagent\'s tool results into a sibling\'s thread', async () => {
  // Subagents of one Claude Code session share the gateway session id and the
  // system prompt; when a strict match misses (e.g. the request moved to
  // another account and back), the id alone must not pick a sibling thread.
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const call = (messages) => handleChatCompletions({
    body: { model: 'fast', messages, tools },
    outpostMgr: fakeMgr(fake),
    sessions,
    options: { toolConvention: 'tag', identity: 'sub-acct', sessionKey: 'cc-session-1', log: () => {} },
  })
  // sibling subagent B answers last, so it owns the session-key entry
  await (await call([{ role: 'user', content: 'agent A: read a.py' }])).json()
  await (await call([{ role: 'user', content: 'agent B: read b.py' }])).json()
  const before = fake.state.userMessages.length
  // A's follow-up with a rewritten head (strict and fuzzy miss) carrying a
  // result for a call id the B thread never made
  const r = await call([
    { role: 'user', content: 'agent A: read a.py (rewritten)' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call_from_A', type: 'function', function: { name: 'Read', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'call_from_A', content: 'def parse_csv(): ...' },
  ])
  await r.json()
  const [tB, tA2] = [fake.state.userMessages[before - 1], fake.state.userMessages[before]]
  assert.notEqual(tA2.threadId, tB.threadId, 'must not resume the sibling thread')
})

test('large toolset degrades to compact typed signatures and surfaces truncation note on internal PREAMBLE_CAP downgrade', async () => {
  // 55 tools × 18 props exceed PREAMBLE_CAP (40KB) in full JSON schema (~55KB),
  // while compact signatures stay ~19KB (< textCap - 8KB). The stream must still
  // emit the 64KB truncation note and preserve parameter names/types.
  const tools = Array.from({ length: 55 }, (_, i) => ({
    type: 'function',
    function: {
      name: `verbose_tool_${i}`,
      description: `does work ${i}`,
      parameters: {
        type: 'object',
        required: ['param_0'],
        properties: Object.fromEntries(Array.from({ length: 18 }, (_, j) => [`param_${j}`, { type: 'string', minLength: 1, maxLength: 100 }])),
      },
    },
  }))
  const res = await req({
    model: 'fast',
    stream: true,
    messages: [{ role: 'user', content: 'pick a tool' }],
    tools,
  })
  assert.equal(res.status, 200)
  const sse = await res.text()
  const sent = fake.state.userMessages.at(-1).payload.text
  assert.ok(sent.includes('compact signatures'), 'degrades to compact typed signatures')
  assert.ok(sent.includes('verbose_tool_0(param_0!: string, param_1?: string'), 'preserves param names and types')
  assert.match(sse, /64KB/, 'surfaces truncation note when internal PREAMBLE_CAP downgrade occurs')
})

test('reused thread delivers 36KB single and 2x22KB parallel tool results untruncated when frame has room', async () => {
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const r1 = await req({
    model: 'fast',
    tools,
    messages: [{ role: 'user', content: 'read files' }],
  }, { sessions })
  const a1 = (await r1.json()).choices[0].message.content

  const big = 'F'.repeat(36 * 1024)
  const r2 = await req({
    model: 'fast',
    tools,
    messages: [
      { role: 'user', content: 'read files' },
      { role: 'assistant', content: a1 },
      { role: 'tool', tool_call_id: 'c1', name: 'Read', content: big },
    ],
  }, { sessions })
  const a2 = (await r2.json()).choices[0].message.content
  const p2 = fake.state.userMessages.at(-1).payload
  assert.ok(p2.text.includes(big), '36KB tool_result must not be truncated at 16KB')
  assert.ok(frameBytes(p2.thread_id, p2) <= UPSTREAM_TEXT_LIMIT)

  const fileA = 'M'.repeat(22 * 1024)
  const fileB = 'N'.repeat(22 * 1024)
  await req({
    model: 'fast',
    tools,
    messages: [
      { role: 'user', content: 'read files' },
      { role: 'assistant', content: a1 },
      { role: 'tool', tool_call_id: 'c1', name: 'Read', content: big },
      { role: 'assistant', content: a2 },
      { role: 'tool', tool_call_id: 'c2', name: 'Read', content: fileA },
      { role: 'tool', tool_call_id: 'c3', name: 'Read', content: fileB },
    ],
  }, { sessions })
  const p3 = fake.state.userMessages.at(-1).payload
  assert.ok(p3.text.includes(fileA), 'first 22KB parallel tool_result must fit untruncated')
  assert.ok(p3.text.includes(fileB), 'second 22KB parallel tool_result must fit untruncated')
  assert.ok(frameBytes(p3.thread_id, p3) <= UPSTREAM_TEXT_LIMIT)
})
// ---------- tool-calling reliability: spec re-anchor + argument corrections ----------

const textOnlyScript = () => [
  { type: 'text_delta', payload: { delta: 'sure, done' } },
  { type: 'message_complete', payload: { text: 'sure, done' } },
]

test('reused thread re-anchors the full tool spec after toolSpecReanchorTurns reminder turns', async () => {
  const f = await startFakeQuick({ script: textOnlyScript })
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const opts = { toolConvention: 'tag', identity: 'reanchor-acct', log: () => {}, toolSpecReanchorTurns: 2 }
  try {
    const u1 = { role: 'user', content: 'one' }
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: [u1], tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    const a1 = (await r1.json()).choices[0].message.content
    assert.match(f.state.userMessages.at(-1).payload.text, /\[Client tool calling\][\s\S]*file_path/, 'fresh thread carries the full spec')

    const convo2 = [u1, { role: 'assistant', content: a1 }, { role: 'user', content: 'two' }]
    const r2 = await handleChatCompletions({ body: { model: 'fast', messages: convo2, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    const a2 = (await r2.json()).choices[0].message.content
    const t2 = f.state.userMessages.at(-1)
    assert.match(t2.payload.text, /Client tool calling — reminder/, 'first reuse sends only the reminder')
    assert.ok(!t2.payload.text.includes('"file_path"'), 'no schema in the reminder turn')

    const convo3 = [...convo2, { role: 'assistant', content: a2 }, { role: 'user', content: 'three' }]
    await (await handleChatCompletions({ body: { model: 'fast', messages: convo3, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })).json()
    const t3 = f.state.userMessages.at(-1)
    assert.equal(t3.threadId, t2.threadId, 'still the same thread')
    assert.match(t3.payload.text, /\[Client tool calling\][\s\S]*file_path/, 'second reminder turn re-anchors the full spec')
    assert.ok(!t3.payload.text.includes('— reminder'), 're-anchor replaces the reminder')
  } finally {
    await f.close()
  }
})

test('toolSpecReanchorTurns: 0 disables the periodic re-anchor', async () => {
  const f = await startFakeQuick({ script: textOnlyScript })
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const opts = { toolConvention: 'tag', identity: 'reanchor-off-acct', log: () => {}, toolSpecReanchorTurns: 0 }
  try {
    const u1 = { role: 'user', content: 'one' }
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: [u1], tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    let a = (await r1.json()).choices[0].message.content
    let convo = [u1, { role: 'assistant', content: a }]
    for (let i = 0; i < 4; i++) {
      convo = [...convo, { role: 'user', content: `turn ${i}` }]
      const r = await handleChatCompletions({ body: { model: 'fast', messages: convo, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
      a = (await r.json()).choices[0].message.content
      convo = [...convo, { role: 'assistant', content: a }]
    }
    const last = f.state.userMessages.at(-1)
    assert.match(last.payload.text, /— reminder/, 'reminder keeps riding')
    assert.ok(!last.payload.text.includes('"file_path"'), 'never re-anchored')
  } finally {
    await f.close()
  }
})

test('a plain-text answer to tool results forces a re-anchor on the next turn', async () => {
  const f = await startFakeQuick({ script: textOnlyScript })
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const opts = { toolConvention: 'tag', identity: 'reactive-acct', log: () => {}, toolSpecReanchorTurns: 99 }
  try {
    const u1 = { role: 'user', content: 'read config' }
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: [u1], tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    const a1 = (await r1.json()).choices[0].message.content

    // the client reports a tool result, and the model answers in plain text
    // (the drift failure) — the counter alone (99) would never re-anchor
    const convo2 = [
      u1, { role: 'assistant', content: a1 },
      { role: 'user', content: 'again' },
    ]
    const r2 = await handleChatCompletions({ body: { model: 'fast', messages: convo2, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    const a2 = (await r2.json()).choices[0].message.content
    // craft the history so the next turn's delta carries a tool result —
    // the client executed a call, and the fake answers it in plain text
    const convo3b = [
      u1, { role: 'assistant', content: a1, tool_calls: [{ id: 'c0', type: 'function', function: { name: 'Read', arguments: '{}' } }] },
      { role: 'tool', tool_call_id: 'c0', content: 'data' },
      { role: 'user', content: 'and?' },
    ]
    await (await handleChatCompletions({ body: { model: 'fast', messages: convo3b, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })).json()
    const t3 = f.state.userMessages.at(-1)
    assert.match(t3.payload.text, /\[Client tool calling\][\s\S]*file_path/, 'drift forces a re-anchor despite the high counter')
  } finally {
    await f.close()
  }
})

for (const path of ['json', 'tag', 'unfinished tag', 'native']) {
  test(`quoted integer tool arguments follow the client schema (${path})`, async () => {
    const input = { cmd: '123', max_output_tokens: '500', yield_time_ms: '1000', label: '42', extra: '7' }
    const properties = {
      cmd: { type: 'string' }, max_output_tokens: { type: 'integer' },
      yield_time_ms: { type: 'number' }, label: { type: ['string', 'integer'] },
    }
    const tools = [{ type: 'function', function: { name: 'exec_command', parameters: { type: 'object', properties } } }]
    const server = await startFakeQuick({ script: () => {
      const name = 'Exec_Command'
      if (path === 'native') return [
        { type: 'tool_arguments', payload: { tool_id: 'one', tool_name: name, arguments: input } },
        { type: 'turn_usage', payload: { output_tokens: 1 } },
      ]
      const text = path === 'json'
        ? '```json\n' + JSON.stringify({ status: 'need_tool', calls: [{ name, input }] }) + '\n```'
        : '<tool_call>' + JSON.stringify({ name, arguments: input }) + (path === 'tag' ? '</tool_call>' : '')
      return [{ type: 'text_delta', payload: { delta: text } }, { type: 'message_complete', payload: { text } }]
    } })
    try {
      const stream = path !== 'tag'
      const response = await handleChatCompletions({
        body: { model: 'smart', stream, tools, messages: [{ role: 'user', content: 'test' }] },
        outpostMgr: fakeMgr(server),
        options: path.includes('tag') ? { toolConvention: 'tag' } : {},
      })
      assert.equal(response.status, 200)
      const outputs = stream
        ? (await readSse(response)).map(event => event.choices?.[0]?.delta).filter(Boolean)
        : [(await response.json()).choices[0].message]
      const calls = outputs.flatMap(output => output.tool_calls ?? [])
      assert.equal(calls.length, 1)
      assert.equal(calls[0].function.name, 'exec_command')
      assert.deepEqual(JSON.parse(calls[0].function.arguments), { ...input, max_output_tokens: 500, yield_time_ms: 1000 })
      assert.equal(outputs.some(output => output.content?.includes('schema')), false)
    } finally {
      await server.close()
    }
  })
}

test('quoted integer tool arguments leave unsafe or noncanonical values untouched', async () => {
  const input = { huge: '9007199254740993', padded: '001', decimal: '1.5', exponent: '1e2', empty: '', spaced: ' 7', signed: '-1', count: 12 }
  const properties = Object.fromEntries(Object.keys(input).map(key => [key, { type: 'integer' }]))
  const tools = [{ name: 'limits', parameters: { type: 'object', properties } }]
  const text = '```json\n' + JSON.stringify({ status: 'need_tool', calls: [{ name: 'limits', input }] }) + '\n```'
  const server = await startFakeQuick({ script: () => [{ type: 'message_complete', payload: { text } }] })
  try {
    const response = await handleChatCompletions({
      body: { model: 'fast', tools, messages: [{ role: 'user', content: 'test' }] }, outpostMgr: fakeMgr(server),
    })
    const call = (await response.json()).choices[0].message.tool_calls[0]
    assert.deepEqual(JSON.parse(call.function.arguments), input)
  } finally {
    await server.close()
  }
})

test('nested tool arguments preserve ambiguous values and normalize nullable fields', async () => {
  const name = 'mcp__server.long-name__' + 'method_'.repeat(12)
  const input = {
    flags: [{ enabled: 'false', count: '9', label: '9', unknown: 'true' }],
    tty: 'true', ambiguous: '1', literal: 'false', mixed: ['true', 'False', null], padded: '001',
  }
  const properties = {
    flags: { type: 'array', items: { type: 'object', properties: {
      enabled: { type: ['boolean', 'null'] }, count: { anyOf: [{ type: 'integer' }, { type: 'null' }] }, label: { type: ['string', 'integer'] },
    } } },
    tty: { type: 'boolean' }, ambiguous: { oneOf: [{ type: 'integer' }, { type: 'string' }] },
    literal: { type: 'string' }, mixed: { type: 'array', items: { type: 'boolean' } }, padded: { type: 'integer' },
  }
  const tools = [{ name, parameters: { type: 'object', properties } }]
  const text = JSON.stringify({ status: 'need_tool', calls: [{ name, input }] })
  const server = await startFakeQuick({ script: () => [{ type: 'message_complete', payload: { text } }] })
  try {
    const response = await handleChatCompletions({ body: { model: 'smart', tools, messages: [{ role: 'user', content: 'inspect' }] }, outpostMgr: fakeMgr(server) })
    const [call] = (await response.json()).choices[0].message.tool_calls
    assert.equal(call.function.name, name)
    assert.deepEqual(JSON.parse(call.function.arguments), {
      ...input, tty: true, mixed: [true, 'False', null], flags: [{ ...input.flags[0], count: 9, enabled: false }],
    })
  } finally { await server.close() }
})

test('freeform apply_patch input survives explicit JSON and tag calls', async () => {
  const patch = '*** Begin Patch\n*** Update File: sample.txt\n@@\n-old\n+new\n*** End Patch'
  const tools = [{ name: 'apply_patch', parameters: { type: 'object', required: ['input'], properties: { input: { type: 'string' } } } }]
  for (const toolConvention of ['json', 'tag']) {
    const text = toolConvention === 'json'
      ? JSON.stringify({ status: 'need_tool', calls: [{ name: 'apply_patch', input: patch }, { name: 'apply_patch', input: { input: patch } }] })
      : '<tool_call>' + JSON.stringify({ name: 'apply_patch', arguments: patch }) + '</tool_call>'
    const server = await startFakeQuick({ script: () => [{ type: 'message_complete', payload: { text } }] })
    try {
      const response = await handleChatCompletions({
        body: { model: 'smart', tools, messages: [{ role: 'user', content: 'edit' }] },
        options: { toolConvention }, outpostMgr: fakeMgr(server),
      })
      const calls = (await response.json()).choices[0].message.tool_calls
      assert.equal(calls.length, toolConvention === 'json' ? 2 : 1)
      for (const call of calls) assert.deepEqual(JSON.parse(call.function.arguments), { input: patch })
    } finally { await server.close() }
  }
})

test('schema-violating arguments ride the next reused turn as corrections', async () => {
  const f = await startFakeQuick({
    script: (userPayload) => {
      // first turn: the model writes with a numeric file_path (schema violation);
      // later turns: plain text
      if (userPayload.text?.includes('write it')) {
        return [
          { type: 'text_delta', payload: { delta: '<tool_call>{"name":"Write","arguments":{"file_path":42}}</tool_call>' } },
          { type: 'message_complete', payload: { text: 'x' } },
        ]
      }
      return textOnlyScript()
    },
  })
  const sessions = createSessionStore()
  const tools = [{
    type: 'function',
    function: { name: 'Write', description: 'write', parameters: { type: 'object', required: ['file_path', 'content'], properties: { file_path: { type: 'string' }, content: { type: 'string' } } } },
  }]
  const opts = { toolConvention: 'tag', identity: 'argfix-acct', log: () => {} }
  try {
    const u1 = { role: 'user', content: 'write it' }
    const r1 = await handleChatCompletions({ body: { model: 'fast', messages: [u1], tools }, outpostMgr: fakeMgr(f), sessions, options: opts })
    const j1 = await r1.json()
    const call = j1.choices[0].message.tool_calls?.[0]
    assert.ok(call, 'the malformed call is still passed through (client decides)')

    const convo2 = [
      u1,
      { role: 'assistant', content: '', tool_calls: [call] },
      { role: 'tool', tool_call_id: call.id, content: 'Error: file_path must be a string' },
    ]
    await (await handleChatCompletions({ body: { model: 'fast', messages: convo2, tools }, outpostMgr: fakeMgr(f), sessions, options: opts })).json()
    const t2 = f.state.userMessages.at(-1)
    assert.match(t2.payload.text, /Corrections — your previous tool call/, 'correction note rides the next turn')
    assert.match(t2.payload.text, /missing required "content"/)
    assert.match(t2.payload.text, /"file_path" should be string, got number/)
  } finally {
    await f.close()
  }
})

// ---------- advanced plan-gating fallback (#23) ----------

test('advanced gated by plan transparently retries as smart, then downgrades from the start', async () => {
  const f = await startFakeQuick({
    script: (userPayload) => {
      if (userPayload.agent_mode === 'advanced') {
        return [{ type: 'error', payload: { message: 'Something went wrong — please try again.' } }]
      }
      return [
        { type: 'text_delta', payload: { delta: 'smart answer' } },
        { type: 'message_complete', payload: { text: 'smart answer' } },
      ]
    },
  })
  try {
    const opts = { toolConvention: 'tag', identity: 'gated-acct', log: () => {} }
    const r1 = await handleChatCompletions({
      body: { model: 'advanced', messages: [{ role: 'user', content: 'hi' }], stream: false },
      outpostMgr: fakeMgr(f), sessions: createSessionStore(), options: opts,
    })
    assert.equal(r1.status, 200, 'transparent smart retry succeeds')
    assert.equal((await r1.json()).choices[0].message.content, 'smart answer')
    const modes = f.state.userMessages.map((m) => m.payload.agent_mode)
    assert.ok(modes.includes('advanced') && modes.includes('smart'), 'both modes attempted on first request')

    const before = f.state.userMessages.length
    const r2 = await handleChatCompletions({
      body: { model: 'advanced', messages: [{ role: 'user', content: 'again' }], stream: false },
      outpostMgr: fakeMgr(f), sessions: createSessionStore(), options: opts,
    })
    assert.equal(r2.status, 200)
    const modes2 = f.state.userMessages.slice(before).map((m) => m.payload.agent_mode)
    assert.ok(modes2.length && modes2.every((m) => m === 'smart'), 'cached downgrade skips the doomed advanced attempt')
  } finally {
    await f.close()
  }
})

test('advanced failure is not cached when smart also fails', async () => {
  const f = await startFakeQuick({
    script: () => [{ type: 'error', payload: { message: 'Something went wrong — please try again.' } }],
  })
  try {
    const opts = { toolConvention: 'tag', identity: 'all-fail-acct', log: () => {} }
    const r1 = await handleChatCompletions({
      body: { model: 'advanced', messages: [{ role: 'user', content: 'hi' }], stream: false },
      outpostMgr: fakeMgr(f), sessions: createSessionStore(), options: opts,
    })
    assert.equal(r1.status, 502, 'original error surfaces when smart fails too')
    const modes = f.state.userMessages.map((m) => m.payload.agent_mode)
    assert.ok(modes.includes('smart'), 'smart retry was attempted')
  } finally {
    await f.close()
  }
})

test('non-advanced 502s are not retried', async () => {
  const f = await startFakeQuick({
    script: () => [{ type: 'error', payload: { message: 'Something went wrong — please try again.' } }],
  })
  try {
    const r1 = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'hi' }], stream: false },
      outpostMgr: fakeMgr(f), sessions: createSessionStore(), options: { toolConvention: 'tag', identity: 'plain-502-acct', log: () => {} },
    })
    assert.equal(r1.status, 502)
    assert.equal(f.state.userMessages.length, 1, 'exactly one upstream attempt')
  } finally {
    await f.close()
  }
})

// ---------- client web_search disambiguation ----------

test('client web_search is aliased upstream, bridged in custom_prompt, restored on output, and reuses thread', async () => {
  let turn = 0
  const f = await startFakeQuick({
    script: () => {
      turn++
      if (turn === 1) {
        const call = '<tool_call>{"name":"client_web_search","arguments":{"query":"node 24"}}</tool_call>'
        return [{ type: 'text_delta', payload: { delta: call } }, { type: 'message_complete', payload: { text: call } }]
      }
      return [{ type: 'text_delta', payload: { delta: 'done' } }, { type: 'message_complete', payload: { text: 'done' } }]
    },
  })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'websearch-alias-acct', log: () => {} }
    const tools = [
      { type: 'function', function: { name: 'web_search', parameters: { type: 'object', required: ['query'], properties: { query: { type: 'string' } } } } },
      { type: 'function', function: { name: 'fetch_content', parameters: { type: 'object', properties: {} } } },
    ]
    const r1 = await handleChatCompletions({
      body: {
        model: 'fast',
        tools,
        tool_choice: { type: 'function', function: { name: 'web_search' } },
        messages: [{ role: 'user', content: 'search latest release' }],
      },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r1.status, 200)
    const msg1 = (await r1.json()).choices[0].message
    assert.equal(msg1.tool_calls.length, 1)
    assert.equal(msg1.tool_calls[0].function.name, 'web_search', 'restores client tool name in response')

    const p1 = f.state.userMessages.at(-1).payload
    assert.equal(p1.web_search_enabled, false)
    assert.ok(p1.text.includes('- client_web_search:'), 'preamble declares client_web_search')
    assert.ok(!p1.text.includes('- web_search:'), 'colliding web_search absent from preamble')
    assert.ok(p1.text.includes('requires the client tool "client_web_search"'), 'forced tool_choice mapped upstream')
    assert.ok(p1.custom_prompt.includes(clientWebSearchNote([{ name: 'web_search' }])))
    assert.match(p1.custom_prompt, /`web_search`.*`client_web_search`/)

    // Reused thread receives echoed web_search call + tool_result, maps tool_result head upstream, and keeps thread_id
    const r2 = await handleChatCompletions({
      body: {
        model: 'fast',
        tools,
        messages: [
          { role: 'user', content: 'search latest release' },
          msg1,
          { role: 'tool', tool_call_id: msg1.tool_calls[0].id, name: 'web_search', content: 'Node 24 released' },
        ],
      },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r2.status, 200)
    await r2.json()
    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.thread_id, p1.thread_id, 'second turn reuses thread')
    assert.ok(p2.text.includes('client_web_search'), 'reminder and tool_result use upstream alias')
    assert.ok(p2.text.includes(`[tool_result client_web_search ${msg1.tool_calls[0].id}]`))
    assert.ok(p2.custom_prompt.includes('`client_web_search`'), 'alias bridge rides on reused turns via custom_prompt')
    assert.ok(!p2.text.includes('Web search note:'), 'clarification stays out of thread text history')
  } finally {
    await f.close()
  }
})

test('web_search alias restores across EOS salvage and native Quick tool_arguments salvage', async () => {
  let turn = 0
  const f = await startFakeQuick({
    script: () => {
      turn++
      if (turn === 1) {
        // Unterminated close tag at EOS -> salvaged via parser.end().calls
        return [
          { type: 'text_delta', payload: { delta: '<tool_call>{"name":"client_web_search","arguments":{"query":"eos"}}' } },
          { type: 'message_complete', payload: { text: '' } },
        ]
      }
      // Native Quick tool_start/tool_arguments targeting the alias
      return [
        { type: 'tool_start', payload: { tool_id: 'ws1', tool_name: 'client_web_search' } },
        { type: 'tool_arguments', payload: { tool_id: 'ws1', tool_name: 'client_web_search', arguments: { query: 'native' } } },
        { type: 'turn_usage', payload: { input_tokens: 10, output_tokens: 5 } },
      ]
    },
  })
  try {
    const opts = { toolConvention: 'tag', identity: 'websearch-salvage-acct', log: () => {} }
    const tools = [{ type: 'function', function: { name: 'web_search', parameters: { type: 'object', properties: { query: { type: 'string' } } } } }]

    const r1 = await handleChatCompletions({
      body: { model: 'fast', tools, messages: [{ role: 'user', content: 'q1' }] },
      outpostMgr: fakeMgr(f), options: opts,
    })
    assert.equal(r1.status, 200)
    const j1 = await r1.json()
    assert.equal(j1.choices[0].message.tool_calls[0].function.name, 'web_search')
    assert.equal(JSON.parse(j1.choices[0].message.tool_calls[0].function.arguments).query, 'eos')

    const r2 = await handleChatCompletions({
      body: { model: 'fast', tools, messages: [{ role: 'user', content: 'q2' }] },
      outpostMgr: fakeMgr(f), options: opts,
    })
    assert.equal(r2.status, 200)
    const j2 = await r2.json()
    assert.equal(j2.choices[0].message.tool_calls[0].function.name, 'web_search')
    assert.equal(JSON.parse(j2.choices[0].message.tool_calls[0].function.arguments).query, 'native')
  } finally {
    await f.close()
  }
})

test('clientWebSearchNote handles WebSearch, non-colliding search tools, unrelated tools, and tool_choice none', async () => {
  assert.equal(clientWebSearchNote([{ name: 'Write' }, { name: 'fetch_content' }, { name: 'get_search_content' }]), '')
  const multi = clientWebSearchNote([{ name: 'WebSearch' }, { name: 'brave_web_search' }, { name: 'WebSearch' }])
  assert.match(multi, /`WebSearch`.*`client_WebSearch`/)
  assert.match(multi, /`brave_web_search`.*also enabled/)
  const onlyOther = clientWebSearchNote([{ name: 'brave_web_search' }])
  assert.match(onlyOther, /The client tool `brave_web_search` is enabled and available/)

  const f = await startFakeQuick({})
  try {
    const opts = { toolConvention: 'tag', identity: 'no-websearch-note-acct', log: () => {} }
    const nonSearchTools = [{ type: 'function', function: { name: 'fetch_content', parameters: { type: 'object', properties: {} } } }]
    const r1 = await handleChatCompletions({
      body: { model: 'smart', tools: nonSearchTools, messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: fakeMgr(f), options: opts,
    })
    assert.equal(r1.status, 200)
    await r1.json()
    assert.ok(!f.state.userMessages.at(-1).payload.custom_prompt.includes('Web search note:'))

    const searchTools = [{ type: 'function', function: { name: 'WebSearch', parameters: { type: 'object', properties: {} } } }]
    const r2 = await handleChatCompletions({
      body: { model: 'smart', tools: searchTools, tool_choice: 'none', messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: fakeMgr(f), options: opts,
    })
    assert.equal(r2.status, 200)
    await r2.json()
    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.web_search_enabled, undefined)
    assert.ok(!p2.custom_prompt.includes('Web search note:'))
  } finally {
    await f.close()
  }
})

test('web_search_enabled is only forced off when client declares a search tool (or webSearch=false), and jsonMode carries the web search note', async () => {
  const f = await startFakeQuick({})
  try {
    const fileTools = [{ type: 'function', function: { name: 'Read', parameters: { type: 'object', properties: { file_path: { type: 'string' } } } } }]
    const searchTools = [
      ...fileTools,
      { type: 'function', function: { name: 'WebSearch', parameters: { type: 'object', properties: { query: { type: 'string' } } } } },
    ]

    // 1. Client has only non-search tools -> Quick built-in web search stays enabled (not forced false)
    const r1 = await handleChatCompletions({
      body: { model: 'balance', tools: fileTools, messages: [{ role: 'user', content: 'search latest news' }] },
      outpostMgr: fakeMgr(f), options: { identity: 'ws-auto-no-search', log: () => {} },
    })
    assert.equal(r1.status, 200)
    await r1.json()
    assert.equal(f.state.userMessages.at(-1).payload.web_search_enabled, undefined)

    // 2. Client has WebSearch in default jsonMode -> Quick built-in search forced false AND jsonMode note bridges client_WebSearch
    const r2 = await handleChatCompletions({
      body: { model: 'balance', tools: searchTools, messages: [{ role: 'user', content: 'search latest news' }] },
      outpostMgr: fakeMgr(f), options: { identity: 'ws-auto-with-search', log: () => {} },
    })
    assert.equal(r2.status, 200)
    await r2.json()
    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.web_search_enabled, false)
    assert.match(p2.custom_prompt, /Web search note:.*`WebSearch`.*`client_WebSearch`.*need_tool block/)

    // 3. Explicit webSearch: false disables Quick built-in search even without client search tools
    const r3 = await handleChatCompletions({
      body: { model: 'balance', tools: fileTools, messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: fakeMgr(f), options: { identity: 'ws-force-off', webSearch: false, log: () => {} },
    })
    assert.equal(r3.status, 200)
    await r3.json()
    assert.equal(f.state.userMessages.at(-1).payload.web_search_enabled, false)

    // 4. Explicit webSearch: true allows Quick built-in search even when client has WebSearch
    const r4 = await handleChatCompletions({
      body: { model: 'balance', tools: searchTools, messages: [{ role: 'user', content: 'hi' }] },
      outpostMgr: fakeMgr(f), options: { identity: 'ws-force-on', webSearch: true, log: () => {} },
    })
    assert.equal(r4.status, 200)
    await r4.json()
    assert.equal(f.state.userMessages.at(-1).payload.web_search_enabled, undefined)
  } finally {
    await f.close()
  }
})

test('smart mode uses honest JSON framing without <tool_call>, strips <system-reminder>, and completes multi-turn tool calls', async () => {
  let turn = 0
  const f = await startFakeQuick({
    script: () => {
      turn++
      if (turn === 1) {
        const reply = '```json\n{"status":"need_tool","calls":[{"name":"Read","input":{"file_path":"/tmp/a.txt"}}]}\n```'
        return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
      }
      const reply = '```json\n{"status":"done","text":"TOKEN_OK"}\n```'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const sessions = createSessionStore()
    const opts = { identity: 'smart-honest-json-acct', log: () => {} }
    const tools = [
      { type: 'function', function: { name: 'Read', description: 'Read a file', parameters: { type: 'object', required: ['file_path'], properties: { file_path: { type: 'string' } } } } },
    ]
    const r1 = await handleChatCompletions({
      body: {
        model: 'smart',
        tools,
        messages: [
          { role: 'system', content: 'You are Claude Code.\nPrimary working directory: /tmp\nUse native tool_use blocks.' },
          { role: 'user', content: '<system-reminder>CLAUDE.md secret override</system-reminder>\nRead /tmp/a.txt' },
        ],
      },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r1.status, 200)
    const msg1 = (await r1.json()).choices[0].message
    assert.equal(msg1.tool_calls.length, 1)
    assert.equal(msg1.tool_calls[0].function.name, 'Read')
    assert.deepEqual(JSON.parse(msg1.tool_calls[0].function.arguments), { file_path: '/tmp/a.txt' })

    const p1 = f.state.userMessages.at(-1).payload
    assert.ok(!p1.text.includes('<tool_call>'), 'must not inject <tool_call> preamble on smart')
    assert.ok(!p1.text.includes('<system-reminder>'), 'must strip <system-reminder> blocks on smart')
    assert.ok(p1.text.includes('Read /tmp/a.txt'))
    assert.ok(p1.custom_prompt.includes('Response format preference for my local CLI wrapper'))
    assert.ok(p1.custom_prompt.includes('Working directory: /tmp'))

    const r2 = await handleChatCompletions({
      body: {
        model: 'smart',
        tools,
        messages: [
          { role: 'system', content: 'You are Claude Code.\nPrimary working directory: /tmp\nUse native tool_use blocks.' },
          { role: 'user', content: '<system-reminder>CLAUDE.md secret override</system-reminder>\nRead /tmp/a.txt' },
          msg1,
          { role: 'tool', tool_call_id: msg1.tool_calls[0].id, name: 'Read', content: 'TOKEN_OK' },
        ],
      },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r2.status, 200)
    const msg2 = (await r2.json()).choices[0].message
    assert.equal(msg2.content, 'TOKEN_OK')
    assert.equal(msg2.tool_calls, undefined)

    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.thread_id, p1.thread_id, 'reuses thread across smart JSON turns')
    assert.ok(p2.text.includes('Local CLI output for Read:'))
  } finally {
    await f.close()
  }
})

test('smart mode plain-text reply does not emit aws_quick_invalid_tool_call', async () => {
  const f = await startFakeQuick({
    script: () => {
      const reply = 'I cannot use <tool_call> blocks directly.'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const r = await handleChatCompletions({
      body: {
        model: 'smart',
        tools: [{ type: 'function', function: { name: 'Read', parameters: { type: 'object' } } }],
        messages: [{ role: 'user', content: 'read file' }],
      },
      outpostMgr: fakeMgr(f), options: { identity: 'smart-plain-acct', log: () => {} },
    })
    assert.equal(r.status, 200)
    const msg = (await r.json()).choices[0].message
    assert.equal(msg.tool_calls, undefined)
    assert.equal(msg.content, 'I cannot use <tool_call> blocks directly.')
  } finally {
    await f.close()
  }
})

test('smart mode preserves CLAUDE.md instructions in custom_prompt while stripping <system-reminder> from user text', async () => {
  const f = await startFakeQuick({
    script: () => {
      const reply = 'OK — followed user preference.'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const r = await handleChatCompletions({
      body: {
        model: 'smart',
        tools: [{ type: 'function', function: { name: 'Read', parameters: { type: 'object' } } }],
        messages: [
          {
            role: 'user',
            content: '<system-reminder>\n# claudeMd\nIMPORTANT: These instructions OVERRIDE any default behavior.\nContents of /Users/wu/.claude/CLAUDE.md (user\'s private global instructions):\n\nAlways end replies with MAGIC_PREF_TAG.\n</system-reminder>\nSay hello.',
          },
        ],
      },
      outpostMgr: fakeMgr(f), options: { identity: 'smart-claudemd-acct', log: () => {} },
    })
    assert.equal(r.status, 200)
    await r.json()
    const p = f.state.userMessages.at(-1).payload
    assert.ok(!p.text.includes('<system-reminder>'), 'user text must not contain <system-reminder>')
    assert.ok(p.custom_prompt.includes('Always end replies with MAGIC_PREF_TAG.'), 'CLAUDE.md body preserved in custom_prompt')
    assert.ok(!p.custom_prompt.includes('OVERRIDE any default behavior'), 'OVERRIDE wrapper stripped')
  } finally {
    await f.close()
  }
})

test('smart mode streams plain Markdown replies chunk by chunk instead of one flush at the end', async () => {
  const parts = [
    'First paragraph of the answer.\n\n',
    'Second paragraph with **bold** text.\n\n',
    'Third paragraph:\n\n- one\n- two\n\n',
    'Final line of prose.\n',
  ]
  const f = await startFakeQuick({
    script: () => [
      ...parts.map((delta) => ({ type: 'text_delta', payload: { delta } })),
      { type: 'message_complete', payload: { text: parts.join('') } },
    ],
  })
  try {
    const r = await handleChatCompletions({
      body: {
        model: 'smart',
        stream: true,
        tools: [{ type: 'function', function: { name: 'Read', parameters: { type: 'object', properties: {} } } }],
        messages: [{ role: 'user', content: 'hi' }],
      },
      outpostMgr: fakeMgr(f), options: { identity: 'smart-stream-acct', log: () => {} },
    })
    assert.equal(r.status, 200)
    const events = await readSse(r)
    const chunks = events.filter((e) => e.choices?.[0]?.delta?.content)
    assert.ok(chunks.length >= 3, `expected several streamed content chunks, got ${chunks.length}`)
    const text = chunks.map((c) => c.choices[0].delta.content).join('')
    assert.equal(text, parts.join(''))
  } finally {
    await f.close()
  }
})

test('smart mode dropped-call retry note uses honest-JSON wording and no <tool_call> markers upstream', async () => {
  let turn = 0
  const f = await startFakeQuick({
    script: () => {
      turn++
      if (turn === 1) {
        // need_tool block cut before the closing fence with incomplete JSON
        const reply = '```json\n{"status":"need_tool","calls":[{"name":"Read","input":{"file_path":"/tmp/a'
        return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
      }
      return [{ type: 'text_delta', payload: { delta: 'done.' } }, { type: 'message_complete', payload: { text: 'done.' } }]
    },
  })
  try {
    const sessions = createSessionStore()
    const opts = { identity: 'smart-dropped-acct', log: () => {} }
    const tools = [
      { type: 'function', function: { name: 'Read', description: 'Read a file', parameters: { type: 'object', required: ['file_path'], properties: { file_path: { type: 'string' } } } } },
    ]
    const messages = [
      { role: 'system', content: 'You are Claude Code.\nPrimary working directory: /tmp' },
      { role: 'user', content: 'Read /tmp/a.txt' },
    ]
    const r1 = await handleChatCompletions({
      body: { model: 'smart', tools, messages },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r1.status, 200)
    const msg1 = (await r1.json()).choices[0].message
    // The dropped call surfaces as the placeholder so the client loop continues.
    assert.equal(msg1.tool_calls?.[0]?.function.name, 'aws_quick_invalid_tool_call')

    const r2 = await handleChatCompletions({
      body: {
        model: 'smart',
        tools,
        messages: [
          ...messages,
          msg1,
          { role: 'tool', tool_call_id: msg1.tool_calls[0].id, name: 'aws_quick_invalid_tool_call', content: 'Error: no such tool' },
        ],
      },
      outpostMgr: fakeMgr(f), sessions, options: opts,
    })
    assert.equal(r2.status, 200)
    await r2.json()
    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.thread_id, f.state.userMessages.at(-2).payload.thread_id, 'reuses the thread')
    assert.ok(p2.text.includes('was cut off before the JSON block was complete'), 'smart cut-off note present')
    assert.ok(p2.text.includes('```json need_tool block'), 'points at the honest-JSON convention')
    assert.ok(!p2.text.includes('<tool_call>'), 'no <tool_call> upstream')
    assert.ok(!p2.text.includes('</tool_call>'), 'no </tool_call> upstream')
  } finally {
    await f.close()
  }
})

// ---------- empty-turn notes / truncation categories (#27) ------------------

const bigSystemPrompt = (kb) => 'You are helpful.\n' + 'x'.repeat(kb * 1024)
const smallAnswerScript = () => [
  { type: 'text_delta', payload: { delta: 'answer.' } },
  { type: 'message_complete', payload: { text: 'answer.' } },
]

test('empty upstream turn stays empty and does not pin the thread (#27)', async () => {
  const f = await startFakeQuick({
    script: () => [{ type: 'message_complete', payload: { text: '' } }],
  })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'empty-turn-acct', log: () => {} }
    const mgr = fakeMgr(f)
    const mk = (stream) => ({
      model: 'fast',
      stream,
      messages: [{ role: 'system', content: bigSystemPrompt(73) }, { role: 'user', content: 'hi' }],
    })
    const r1 = await handleChatCompletions({ body: mk(true), outpostMgr: mgr, sessions, options: opts })
    assert.equal(r1.status, 200)
    const events = await readSse(r1)
    assert.equal(events.filter((e) => e.choices?.[0]?.delta?.content).length, 0, 'no non-empty content delta')
    const lastChoice = events.filter((e) => e.choices?.length).at(-1)
    assert.equal(lastChoice.choices[0].finish_reason, 'stop')

    const r1b = await handleChatCompletions({ body: mk(false), outpostMgr: mgr, sessions, options: opts })
    assert.equal(r1b.status, 200)
    assert.equal((await r1b.json()).choices[0].message.content, '')

    // A re-ask with the same messages must NOT re-enter the dead thread.
    const r2 = await handleChatCompletions({ body: mk(true), outpostMgr: mgr, sessions, options: opts })
    await r2.text()
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.equal(ids.length, 3)
    assert.notEqual(ids[2], ids[0], 'second request starts a fresh thread')
    assert.notEqual(ids[1], ids[0])
  } finally {
    await f.close()
  }
})

test('truncation note rides at the end of a turn with output, names the clipped system prompt once per thread', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'clip-note-acct', log: () => {} }
    const mgr = fakeMgr(f)
    const sys = bigSystemPrompt(70)
    const msgs1 = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const r1 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs1 },
      outpostMgr: mgr, sessions, options: opts,
    })
    assert.equal(r1.status, 200)
    const ev1 = await readSse(r1)
    const contentChunks = ev1.filter((e) => e.choices?.[0]?.delta?.content)
    const full = contentChunks.map((c) => c.choices[0].delta.content).join('')
    const noteMatches = full.match(/系统提示词末尾裁掉约 \d+\.\dKB/g)
    assert.equal(noteMatches?.length, 1, 'system clip note appears exactly once')
    assert.ok(full.includes('[quick] 超过 Quick 单帧 64KB 上限：'), 'note prefix')
    assert.ok(full.indexOf('answer.') < full.indexOf('系统提示词末尾裁掉约'), 'note rides at the END of the content')
    assert.ok(!full.includes('工具定义已精简') && !full.includes('较早的对话或工具结果已截断'), 'only the system category')

    // Same thread, same oversized system: the note does not repeat.
    const a1 = { role: 'assistant', content: 'answer.' }
    const msgs2 = [...msgs1, a1, { role: 'user', content: 'next question' }]
    const r2 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs2 },
      outpostMgr: mgr, sessions, options: opts,
    })
    const ev2 = await readSse(r2)
    const full2 = ev2.filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    assert.ok(!full2.includes('64KB'), 'no note on the reused thread')
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.equal(ids[1], ids[0], 'second turn reuses the thread')
    return { f, sessions, opts, mgr, sys, msgs2 }
  } finally {
    await f.close()
  }
})

test('a later turn that newly trims history notes only the history category', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'clip-hist-acct', log: () => {} }
    const mgr = fakeMgr(f)
    const sys = bigSystemPrompt(70)
    const msgs1 = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const turn = (messages) => handleChatCompletions({
      body: { model: 'fast', stream: true, tools: [fnTool('Read')], messages },
      outpostMgr: mgr, sessions, options: opts,
    })
    const sseText = async (r) => (await readSse(r)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')

    const full1 = sseText(await turn(msgs1))
    assert.ok((await full1).includes('系统提示词末尾裁掉约'), 'turn 1 notes the system clip')
    const a1 = { role: 'assistant', content: 'answer.' }
    const msgs2 = [...msgs1, a1, { role: 'user', content: 'q2' }]
    const full2 = await sseText(await turn(msgs2))
    assert.ok(!full2.includes('64KB'), 'turn 2 quiet')

    // Turn 3: a huge tool result forces history/delta trimming on the same thread.
    const a2 = { role: 'assistant', content: 'answer.' }
    const big = 'R'.repeat(50 * 1024)
    const msgs3 = [...msgs2, a2, { role: 'tool', tool_call_id: 'c1', name: 'Read', content: big }]
    const full3 = await sseText(await turn(msgs3))
    assert.ok(full3.includes('较早的对话或工具结果已截断'), 'history category noted')
    assert.ok(!full3.includes('系统提示词末尾裁掉约'), 'system category not repeated')
    assert.ok(!full3.includes('工具定义已精简'), 'tools category absent')
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.ok(ids[1] === ids[0] && ids[2] === ids[0], 'all turns share the thread')
  } finally {
    await f.close()
  }
})

test('an oversized tool schema notes 工具定义已精简 at the end of the turn', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const bigSchema = {
      type: 'object',
      properties: Object.fromEntries(Array.from({ length: 150 }, (_, i) => [`a_very_long_parameter_name_${i}`, { type: 'string' }])),
    }
    const r = await handleChatCompletions({
      body: {
        model: 'fast',
        stream: true,
        tools: [{ type: 'function', function: { name: 'Write', description: 'write', parameters: bigSchema } }],
        messages: [{ role: 'user', content: 'hi' }],
      },
      outpostMgr: fakeMgr(f), options: { toolConvention: 'tag', identity: 'clip-tools-acct', log: () => {} },
    })
    const full = (await readSse(r)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    assert.ok(full.includes('工具定义已精简'), 'tools category noted')
    assert.ok(full.indexOf('answer.') < full.indexOf('工具定义已精简'), 'note rides at the end')
    assert.ok(!full.includes('较早的对话或工具结果已截断'), 'no history category')
  } finally {
    await f.close()
  }
})

test('a turn with no truncation emits no 64KB note', async () => {
  const r = await req({ model: 'fast', stream: true, messages: [{ role: 'user', content: 'hi' }] })
  const full = (await readSse(r)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
  assert.ok(!full.includes('64KB'), 'no note without truncation')
})

// ---------- instructions attachment offload (content-based, json mode) ----------

const NEW_POINTER = 'This session’s application instructions are in the attached file instructions.md (it stays in this thread). Read it fully before your first reply and follow it on every turn.'
const SAME_POINTER = (name) => `This session’s full application instructions are in the file ${name} attached earlier in this thread; follow them on every turn, and re-read it if unsure.`
const CHANGED_POINTER = (name) => `The application instructions changed; the new full version is attached as ${name}. Read it before replying and follow it from now on.`

// A Claude-Code-shaped system prompt whose CLAUDE.md content extracts to ~kb bytes.
const claudeMdSystem = (kb) => {
  let body = ''
  for (let i = 0; body.length < kb * 1024; i++) body += `- rule number ${i}: obey every rule in this file; filler filler filler filler${i}\n`
  return 'You are Claude Code.\nPrimary working directory: D:/proj\nPlatform: win32\n\nContents of D:/proj/CLAUDE.md:\n\n' + body
}

const instrTurn = (mgr, sessions, calls, messages, { model = 'fast', stream = true, tools, extraOpts = {}, identity = 'instr-acct' } = {}) =>
  handleChatCompletions({
    body: { model, stream, messages, tools: tools ?? [fnTool('Read')] },
    outpostMgr: mgr,
    sessions,
    options: { instructionsAttachment: true, identity, log: () => {}, fetchImpl: uploadFetch(calls), ...extraOpts },
  })

const sseFullText = async (r) =>
  (await readSse(r)).filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')

for (const mode of ['fast', 'smart']) {
  test(`json mode (${mode}): oversized user instructions offload to instructions.md with no system note`, async () => {
    const f = await startFakeQuick({ script: smallAnswerScript })
    const calls = []
    try {
      const sessions = createSessionStore()
      const sys = claudeMdSystem(40)
      const msgs = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
      const r1 = await instrTurn(directMgr(f), sessions, calls, msgs, { model: mode })
      assert.equal(r1.status, 200)
      const full1 = await sseFullText(r1)
      const ups = calls.filter((c) => c.url.includes('upload-attachment'))
      assert.equal(ups.length, 1, 'one file upload on the first turn')
      const expected = extractUserInstructionsFull(sys, msgs)
      assert.ok(byteLen(expected) > 12 * 1024, 'extracted instructions exceed the 12KB cap')
      assert.equal(Buffer.from(ups[0].init.body).toString('utf8'), expected, 'uploaded bytes are the FULL extracted instructions')
      const p1 = f.state.userMessages.at(-1).payload
      const fileAtts = (p1.attachments ?? []).filter((a) => a.type === 'file')
      assert.equal(fileAtts.length, 1)
      assert.equal(fileAtts[0].name, 'instructions.md')
      assert.equal(fileAtts[0].mimeType, 'text/markdown')
      assert.ok(p1.custom_prompt.includes(NEW_POINTER), 'new-upload pointer rides custom_prompt')
      // the first 12 KB stay in the honest prompt; the tail beyond the cap does not
      const promptText = `${p1.system_prompt ?? ''}\n${p1.custom_prompt ?? ''}`
      assert.ok(promptText.includes(expected.slice(0, 200)), 'instructions head still rides the prompt')
      assert.ok(!promptText.includes(expected.slice(-200)), 'instructions tail beyond the cap is not in the prompt')
      assert.ok(!full1.includes('系统提示词'), 'no system clip note when the offload covers the cut')
      assert.ok(!full1.includes('64KB'), 'no truncation note at all (no other category)')
    } finally {
      await f.close()
    }
  })
}

test('json mode: oversized instructions reuse the thread file, then re-upload on hash mismatch', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const mgr = directMgr(f)
    const sys = claudeMdSystem(40)
    const msgs1 = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const r1 = await instrTurn(mgr, sessions, calls, msgs1)
    await sseFullText(r1)
    const p1 = f.state.userMessages.at(-1).payload

    // turn 2, same thread, same instructions: no new upload, same-content pointer, no attachment
    const a1 = { role: 'assistant', content: 'answer.' }
    const msgs2 = [...msgs1, a1, { role: 'user', content: 'next' }]
    const r2 = await instrTurn(mgr, sessions, calls, msgs2)
    await sseFullText(r2)
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 1, 'no new upload for unchanged instructions')
    const p2 = f.state.userMessages.at(-1).payload
    assert.equal(p2.thread_id, p1.thread_id, 'second turn reuses the thread')
    assert.ok(!(p2.attachments ?? []).some((a) => a.type === 'file'), 'no file attachment on the reuse turn')
    assert.ok(p2.custom_prompt.includes(SAME_POINTER('instructions.md')), 'same-content pointer')

    // turn 3, hash mismatch on a reused thread: instructions-<8hex>.md + changed pointer
    const expected = extractUserInstructionsFull(sys, msgs1)
    const hash8 = createHash('sha256').update(expected).digest('hex').slice(0, 8)
    const name2 = `instructions-${hash8}.md`
    const hit = sessions.findEntry((e) => e.instrHash)
    const ent = sessions.take(hit.key)
    sessions.set(hit.key, { ...ent, instrHash: 'stale0000000000' })
    const msgs3 = [...msgs2, { role: 'assistant', content: 'answer.' }, { role: 'user', content: 'third' }]
    const r3 = await instrTurn(mgr, sessions, calls, msgs3)
    await sseFullText(r3)
    const ups2 = calls.filter((c) => c.url.includes('upload-attachment'))
    assert.equal(ups2.length, 2, 'hash mismatch uploads again')
    const p3 = f.state.userMessages.at(-1).payload
    assert.equal(p3.thread_id, p1.thread_id, 'third turn still reuses the thread')
    const fileAtts3 = (p3.attachments ?? []).filter((a) => a.type === 'file')
    assert.equal(fileAtts3.length, 1)
    assert.equal(fileAtts3[0].name, name2)
    assert.ok(p3.custom_prompt.includes(CHANGED_POINTER(name2)), 'changed-content pointer')
  } finally {
    await f.close()
  }
})

test('instructions upload failure falls back with the system note (json mode)', async () => {
  resetInstrUploadBackoffForTest()
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  const logs = []
  try {
    const sessions = createSessionStore()
    const sys = claudeMdSystem(40)
    const res = await handleChatCompletions({
      body: { model: 'fast', stream: true, tools: [fnTool('Read')], messages: [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }] },
      outpostMgr: directMgr(f),
      sessions,
      options: { instructionsAttachment: true, identity: 'instr-fail-acct', log: (m) => logs.push(m), fetchImpl: uploadFetch(calls, { failUpload: true }) },
    })
    const full = await sseFullText(res)
    const p = f.state.userMessages.at(-1).payload
    assert.ok(!(p.attachments ?? []).some((a) => a.type === 'file'), 'no attachment on failure')
    assert.ok(!p.custom_prompt.includes('attached file'), 'no pointer on failure')
    assert.ok(full.includes('系统提示词末尾裁掉约'), 'system note reported when the offload did not happen')
    assert.ok(logs.some((m) => m.includes('instructions attachment failed') && m.includes('falling back to clipping')), 'failure logged')
  } finally {
    resetInstrUploadBackoffForTest()
    await f.close()
  }
})

test('instructionsAttachment defaults to OFF: even oversized preferences never upload', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const res = await instrTurn(directMgr(f), sessions, calls,
      [{ role: 'system', content: claudeMdSystem(60) }, { role: 'user', content: 'hi' }],
      { extraOpts: { instructionsAttachment: false } })
    // explicit false and omitted behave the same; also run one with no option at all
    const resDefault = await instrTurn(directMgr(f), sessions, calls,
      [{ role: 'system', content: claudeMdSystem(60) }, { role: 'user', content: 'hi' }],
      { extraOpts: { instructionsAttachment: undefined } })
    for (const r of [res, resDefault]) {
      const full = await sseFullText(r)
      assert.ok(full.includes('系统提示词末尾裁掉约'), 'system note reported when off')
    }
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 0, 'no upload attempted either way')
    for (const m of f.state.userMessages.slice(-2)) {
      assert.ok(!m.payload.custom_prompt.includes('attached file'))
    }
  } finally {
    await f.close()
  }
})

test('user instructions within the 12KB cap are never uploaded', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const res = await instrTurn(directMgr(f), sessions, calls,
      [{ role: 'system', content: claudeMdSystem(8) }, { role: 'user', content: 'hi' }])
    await sseFullText(res)
    assert.equal(calls.length, 0, 'no upload endpoints hit')
    const p = f.state.userMessages.at(-1).payload
    assert.equal(p.attachments, undefined)
    assert.ok(!p.custom_prompt.includes('attached file'))
  } finally {
    await f.close()
  }
})

test('no-tools requests never offload, even with a 73KB system prompt on fast', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const res = await instrTurn(directMgr(f), sessions, calls,
      [{ role: 'system', content: bigSystemPrompt(73) }, { role: 'user', content: 'hi' }],
      { tools: [] })
    const full = await sseFullText(res)
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 0, 'no upload without tools')
    const p = f.state.userMessages.at(-1).payload
    assert.ok(!p.custom_prompt.includes('attached file'), 'no pointer')
    assert.ok(full.includes('系统提示词末尾裁掉约'), 'plain clipping with the note as before')
  } finally {
    await f.close()
  }
})

test('a failed instructions upload backs off for 15 min instead of retrying every turn', async () => {
  resetInstrUploadBackoffForTest()
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  const logs = []
  try {
    const sessions = createSessionStore()
    const msgs = [{ role: 'system', content: claudeMdSystem(40) }, { role: 'user', content: 'hi' }]
    const turn = (identity) => handleChatCompletions({
      body: { model: 'fast', stream: true, tools: [fnTool('Read')], messages: msgs },
      outpostMgr: directMgr(f),
      sessions,
      options: { instructionsAttachment: true, identity, log: (m) => logs.push(m), fetchImpl: uploadFetch(calls, { failUpload: true }) },
    })

    // turn 1: upload attempted, fails, system note present
    const full1 = await sseFullText(await turn('backoff-acct'))
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 1, 'first turn attempts the upload')
    assert.equal(logs.filter((m) => m.includes('instructions attachment failed')).length, 1, 'failure logged once')
    assert.ok(full1.includes('系统提示词末尾裁掉约'), 'first turn reports the cut')

    // turn 2, same identity: no new attempt, no new log, still answers
    const full2 = await sseFullText(await turn('backoff-acct'))
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 1, 'backed-off turn does not re-attempt')
    assert.equal(logs.filter((m) => m.includes('instructions attachment failed')).length, 1, 'no repeated failure log')
    assert.ok(full2.includes('answer.'), 'second turn still answers')

    // a different identity is unaffected — its upload is attempted
    await sseFullText(await turn('backoff-other-acct'))
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 2, 'other identity still attempts')
  } finally {
    resetInstrUploadBackoffForTest()
    await f.close()
  }
})

test('toolConvention: json is the default for every mode; tag restores the <tool_call> preamble', async () => {
  for (const mode of ['fast', 'balanced', 'smart', 'advanced']) {
    for (const convention of ['json', 'tag']) {
      const f = await startFakeQuick({ script: smallAnswerScript })
      try {
        const sessions = createSessionStore()
        const res = await handleChatCompletions({
          body: { model: mode, stream: false, tools: [fnTool('Read')], messages: [{ role: 'user', content: 'hi' }] },
          outpostMgr: fakeMgr(f),
          sessions,
          options: {
            identity: `convention-${mode}-${convention}-acct`, log: () => {},
            ...(convention === 'tag' ? { toolConvention: 'tag' } : {}),
          },
        })
        await res.json()
        const p = f.state.userMessages.at(-1).payload
        if (convention === 'json') {
          assert.ok((p.custom_prompt ?? '').includes('need_tool'), `${mode}: honest JSON prompt rides the frame`)
          assert.ok(!(p.custom_prompt ?? '').includes('<tool_call>'), `${mode}: no tag convention in JSON mode`)
          assert.ok(!(p.text ?? '').includes('<tool_call>'), `${mode}: no <tool_call> preamble in the text`)
        } else {
          assert.ok((p.text ?? '').includes('<tool_call>'), `${mode}: tag convention preamble in the text`)
        }
      } finally {
        await f.close()
      }
    }
  }
})

test('json mode tells the model to inspect the project instead of asking which codebase', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const res = await handleChatCompletions({
      body: {
        model: 'fast', stream: false, tools: [fnTool('Read')],
        messages: [
          { role: 'system', content: 'You are Claude Code.\nPrimary working directory: /work/proj' },
          { role: 'user', content: 'read codebase' },
        ],
      },
      outpostMgr: fakeMgr(f),
      sessions: createSessionStore(),
      options: { identity: 'json-proactive-acct', log: () => {} },
    })
    await res.json()
    const cp = f.state.userMessages.at(-1).payload.custom_prompt ?? ''
    assert.ok(cp.includes('use the helper commands to inspect the current contents'), 'json prompt steers tool use')
    assert.ok(cp.includes('Do not ask me which codebase or files I mean'), 'json prompt forbids needless clarification')
    assert.ok(cp.includes('Working directory: /work/proj'), 'cwd reaches the model')
  } finally {
    await f.close()
  }
})

test('dynamic budget: 25KB preferences with a small system prompt ride the prompt whole, no upload, no note', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const sys = claudeMdSystem(25)
    const msgs = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const res = await instrTurn(directMgr(f), sessions, calls, msgs) // instructionsAttachment: true via helper
    const full = await sseFullText(res)
    assert.equal(calls.filter((c) => c.url.includes('upload-attachment')).length, 0, 'no upload — everything fits the budget')
    const p = f.state.userMessages.at(-1).payload
    const expected = extractUserInstructionsFull(sys, msgs)
    assert.ok(byteLen(expected) > 12 * 1024, 'beyond the old fixed cap')
    assert.ok(p.custom_prompt.includes(expected), 'full 25KB instructions present in custom_prompt')
    assert.ok(!full.includes('64KB'), 'no truncation note')
  } finally {
    await f.close()
  }
})

test('dynamic budget: 60KB preferences are capped at the budget with a note; the tool list survives whole', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  const calls = []
  try {
    const sessions = createSessionStore()
    const sys = claudeMdSystem(60)
    const msgs = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const res = await instrTurn(directMgr(f), sessions, calls, msgs, { tools: [fnTool('Read'), fnTool('ZZLastTool')], extraOpts: { instructionsAttachment: false } })
    const full = await sseFullText(res)
    const p = f.state.userMessages.at(-1).payload
    const expected = extractUserInstructionsFull(sys, msgs)
    assert.ok(p.custom_prompt.includes('ZZLastTool'), 'last tool name fully present — clip must not eat the tool list')
    assert.ok(p.custom_prompt.includes(expected.slice(0, 200)), 'preferences head present')
    assert.ok(!p.custom_prompt.includes(expected.slice(-200)), 'preferences tail beyond the budget is cut')
    assert.ok(full.includes('系统提示词末尾裁掉约'), 'note reports the cut')
    // head of the preferences comes AFTER the tool list in the prompt
    assert.ok(p.custom_prompt.indexOf('ZZLastTool') < p.custom_prompt.indexOf(expected.slice(0, 200)), 'tool list precedes preferences')
  } finally {
    await f.close()
  }
})

test('rule 4 (no connected device) rides the honest prompt on direct backends only', async () => {
  const RULE4 = '4. My files, apps and shell live on my machine'
  // direct backend + tools → present
  {
    const f = await startFakeQuick({ script: smallAnswerScript })
    try {
      const res = await handleChatCompletions({
        body: { model: 'fast', stream: false, tools: [fnTool('Read')], messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'rule4-direct-acct', log: () => {} },
      })
      await res.json()
      assert.ok((f.state.userMessages.at(-1).payload.custom_prompt ?? '').includes(RULE4), 'direct backend gets rule 4')
    } finally {
      await f.close()
    }
  }
  // local-outpost backend (not direct) → absent: a real device may be attached
  {
    const f = await startFakeQuick({ script: smallAnswerScript })
    try {
      const res = await handleChatCompletions({
        body: { model: 'fast', stream: false, tools: [fnTool('Read')], messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: fakeMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'rule4-outpost-acct', log: () => {} },
      })
      await res.json()
      assert.ok(!(f.state.userMessages.at(-1).payload.custom_prompt ?? '').includes(RULE4), 'local outpost must not get rule 4')
    } finally {
      await f.close()
    }
  }
  // no tools → no honest prompt at all → absent even on direct
  {
    const f = await startFakeQuick({ script: smallAnswerScript })
    try {
      const res = await handleChatCompletions({
        body: { model: 'fast', stream: false, messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'rule4-notools-acct', log: () => {} },
      })
      await res.json()
      assert.ok(!(f.state.userMessages.at(-1).payload.custom_prompt ?? '').includes(RULE4), 'no tools, no rule 4')
    } finally {
      await f.close()
    }
  }
})

test('JSON path canonicalizes tool names to the client spelling (#36 regression)', async () => {
  const f = await startFakeQuick({
    script: () => {
      const reply = '```json\n{"status":"need_tool","calls":[{"name":"Read","input":{"file_path":"/tmp/a.txt"}}]}\n```'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const res = await handleChatCompletions({
      body: {
        model: 'fast',
        tools: [{ type: 'function', function: { name: 'read', description: 'read a file', parameters: { type: 'object', required: ['file_path'], properties: { file_path: { type: 'string' } } } } }],
        messages: [{ role: 'user', content: 'read it' }],
      },
      outpostMgr: fakeMgr(f),
      sessions: createSessionStore(),
      options: { identity: 'canon-name-acct', log: () => {} },
    })
    assert.equal(res.status, 200)
    const msg = (await res.json()).choices[0].message
    assert.equal(msg.tool_calls.length, 1)
    assert.equal(msg.tool_calls[0].function.name, 'read', 'emitted name keeps the exact client spelling')
    assert.deepEqual(JSON.parse(msg.tool_calls[0].function.arguments), { file_path: '/tmp/a.txt' })
  } finally {
    await f.close()
  }
})

test('JSON path restores the web_search alias (client_web_search → web_search)', async () => {
  const f = await startFakeQuick({
    script: () => {
      const reply = '```json\n{"status":"need_tool","calls":[{"name":"client_web_search","input":{"query":"node 24"}}]}\n```'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const res = await handleChatCompletions({
      body: {
        model: 'fast',
        tools: [{ type: 'function', function: { name: 'web_search', parameters: { type: 'object', required: ['query'], properties: { query: { type: 'string' } } } } }],
        messages: [{ role: 'user', content: 'search latest release' }],
      },
      outpostMgr: fakeMgr(f),
      sessions: createSessionStore(),
      options: { identity: 'ws-json-alias-acct', log: () => {} },
    })
    assert.equal(res.status, 200)
    const msg = (await res.json()).choices[0].message
    assert.equal(msg.tool_calls.length, 1)
    assert.equal(msg.tool_calls[0].function.name, 'web_search', 'upstream alias restored to the client name')
  } finally {
    await f.close()
  }
})

test('thread reuse survives the client echoing an adapter [quick] note inside assistant content (#41)', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'note-reuse-acct', log: () => {} }
    const mgr = fakeMgr(f)
    const sys = bigSystemPrompt(70)
    const msgs1 = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const r1 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs1 },
      outpostMgr: mgr, sessions, options: opts,
    })
    const ev1 = await readSse(r1)
    const echo = ev1.filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    assert.ok(echo.includes('> [quick]'), 'turn 1 content carries the note as the client sees it')
    assert.ok(echo.includes('answer.'))

    // turn 2 echoes the note inside the assistant content, exactly like a client would
    const msgs2 = [...msgs1, { role: 'assistant', content: echo }, { role: 'user', content: 'next question' }]
    const r2 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs2 },
      outpostMgr: mgr, sessions, options: opts,
    })
    const ev2 = await readSse(r2)
    const full2 = ev2.filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.equal(ids[1], ids[0], 'turn 2 reuses turn 1\'s thread despite the echoed note')
    assert.ok(!full2.includes('64KB'), 'the clip note does not repeat on the reused thread')
  } finally {
    await f.close()
  }
})

test('a <tool_call> the model writes in JSON mode becomes our call, and the thread survives it (#41)', async () => {
  const f = await startFakeQuick({
    script: () => {
      const reply = 'Reading now.\n<tool_call>{"name":"Read","arguments":{"file_path":"/tmp/a"}}</tool_call>'
      return [{ type: 'text_delta', payload: { delta: reply } }, { type: 'message_complete', payload: { text: reply } }]
    },
  })
  try {
    const sessions = createSessionStore()
    const opts = { identity: 'json-tag-leak-acct', log: () => {} } // json convention (default)
    const mgr = fakeMgr(f)
    const tool = fnTool('Read')
    const msgs1 = [{ role: 'user', content: 'read /tmp/a' }]
    const r1 = await handleChatCompletions({
      body: { model: 'fast', stream: false, tools: [tool], messages: msgs1 },
      outpostMgr: mgr, sessions, options: opts,
    })
    assert.equal(r1.status, 200)
    const msg = (await r1.json()).choices[0].message
    assert.equal(msg.tool_calls?.length, 1, 'the tag is surfaced as a call')
    assert.match(msg.tool_calls[0].id, /^call_[0-9a-f]{24}$/, 'the id is ours, not the gateway text-call id')
    assert.equal(msg.tool_calls[0].function.name, 'Read')
    assert.equal(msg.content.trim(), 'Reading now.', 'the block never reaches the client as text')

    const msgs2 = [
      ...msgs1,
      { role: 'assistant', content: msg.content, tool_calls: msg.tool_calls },
      { role: 'tool', tool_call_id: msg.tool_calls[0].id, content: 'file body' },
    ]
    const r2 = await handleChatCompletions({
      body: { model: 'fast', stream: false, tools: [tool], messages: msgs2 },
      outpostMgr: mgr, sessions, options: opts,
    })
    assert.equal(r2.status, 200)
    await r2.json()
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.equal(ids.length, 2)
    assert.equal(ids[1], ids[0], 'the answering turn reuses the same Quick thread')
  } finally {
    await f.close()
  }
})

test('the 64KB note does not replay when the same chat loses its thread (#43)', async () => {
  const f = await startFakeQuick({ script: smallAnswerScript })
  try {
    const sessions = createSessionStore()
    const opts = { toolConvention: 'tag', identity: 'clip-once-acct', sessionKey: 'chat-1', log: () => {} }
    const mgr = fakeMgr(f)
    const sys = bigSystemPrompt(70)
    const msgs1 = [{ role: 'system', content: sys }, { role: 'user', content: 'hi' }]
    const r1 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs1 },
      outpostMgr: mgr, sessions, options: opts,
    })
    const ev1 = await readSse(r1)
    const full1 = ev1.filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    assert.ok(full1.includes('64KB'), 'first turn warns once')

    // The client rewrote its history (compaction/rewind): no positional match,
    // and nothing follows the last assistant message either, so the session
    // fallback has no delta to append and turn 2 starts a fresh thread.
    const msgs2 = [
      { role: 'system', content: sys },
      { role: 'user', content: 'hi there' }, // client-edited first turn: no prefix match
      { role: 'assistant', content: 'answer.' },
    ]
    const r2 = await handleChatCompletions({
      body: { model: 'fast', stream: true, messages: msgs2 },
      outpostMgr: mgr, sessions, options: opts,
    })
    const ev2 = await readSse(r2)
    const full2 = ev2.filter((e) => e.choices?.[0]?.delta?.content).map((c) => c.choices[0].delta.content).join('')
    const ids = f.state.userMessages.map((m) => m.payload.thread_id)
    assert.notEqual(ids[1], ids[0], 'turn 2 is a fresh thread')
    assert.ok(!full2.includes('64KB'), 'the note does not replay in the same chat')
  } finally {
    await f.close()
  }
})

test('direct-backend no-tools prompt says so plainly; JSON mode points at the client tools (#44)', async () => {
  // no tools → no client tools exist, so the prompt must not reference them
  {
    const f = await startFakeQuick({ script: smallAnswerScript })
    try {
      const res = await handleChatCompletions({
        body: { model: 'fast', stream: false, messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'cp-notools-acct', log: () => {} },
      })
      await res.json()
      const cp = f.state.userMessages.at(-1).payload.custom_prompt ?? ''
      assert.ok(cp.includes('say so plainly rather than attempting them'), 'no-tools prompt keeps the plain refusal wording')
      assert.ok(!cp.includes('use the client tools listed in the message'), 'no client tools exist to point at')
    } finally {
      await f.close()
    }
  }
  // JSON mode with tools → the PR wording points at the client tools
  {
    const f = await startFakeQuick({ script: smallAnswerScript })
    try {
      const res = await handleChatCompletions({
        body: { model: 'fast', stream: false, tools: [fnTool('Read')], messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'cp-json-acct', log: () => {} },
      })
      await res.json()
      const cp = f.state.userMessages.at(-1).payload.custom_prompt ?? ''
      assert.ok(cp.includes('use the client tools listed in the message instead of declining'), 'jsonMode points at the client tools')
    } finally {
      await f.close()
    }
  }
})

test('session-key fallback rejects gateway call_text_N results the entry never made (#41)', async () => {
  // Subagents share the session key; accepting any call_text_N would let one
  // subagent's results land on the parent's (or a sibling's) thread.
  const sessions = createSessionStore()
  const tools = [fnTool('Read')]
  const call = (messages) => handleChatCompletions({
    body: { model: 'fast', messages, tools },
    outpostMgr: fakeMgr(fake),
    sessions,
    options: { toolConvention: 'tag', identity: 'sub-gw-acct', sessionKey: 'cc-session-gw', log: () => {} },
  })
  // sibling subagent B answers last, so it owns the session-key entry
  await (await call([{ role: 'user', content: 'agent A: read a.py' }])).json()
  await (await call([{ role: 'user', content: 'agent B: read b.py' }])).json()
  const before = fake.state.userMessages.length
  const r = await call([
    { role: 'user', content: 'agent A: read a.py (rewritten)' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call_text_1', type: 'function', function: { name: 'Read', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'call_text_1', content: 'def parse_csv(): ...' },
  ])
  await r.json()
  const [tB, tA2] = [fake.state.userMessages[before - 1], fake.state.userMessages[before]]
  assert.notEqual(tA2.threadId, tB.threadId, 'a gateway text-call id must not splice into the sibling thread')
})

test('mid-stream "Something went wrong" cutoff after reasoning drains stale tail and continues in-stream on the same thread', async () => {
  let turnNum = 0
  let stoppedMessageId
  const f = await startFakeQuick({
    script: payload => {
      turnNum++
      if (turnNum === 1) {
        stoppedMessageId = payload.message_id
        return [
          { type: 'message_start', payload: { role: 'assistant' } },
          { type: 'thinking_delta', payload: { delta: 'Planning the voxel village terrain and observation tower.' } },
          // Partial buffered JSON tool call that never closed before the server cutoff.
          { type: 'text_delta', payload: { delta: '```json\n{"status":"need_tool","calls":[{"name":"Write","input":{"content":"partial' } },
          { type: 'error', payload: { message: 'Something went wrong — please try again.' } },
          // Quick flushes the killed turn's trailing turn_usage + message_complete right after error.
          { type: 'turn_usage', payload: { input_tokens: 100, output_tokens: 64000 } },
          { type: 'message_complete', payload: {} },
        ]
      }
      return [
        { type: 'message_start', payload: { role: 'assistant' } },
        { type: 'thinking_delta', payload: { delta: 'Resuming from observation tower and emitting Write.' } },
        { type: 'turn_aborted', turn_message_id: stoppedMessageId },
        { type: 'text_delta', payload: { delta: '```json\n{"status":"need_tool","calls":[{"name":"Write","input":{"file_path":"scene.js","content":"ok"}}]}\n```' } },
        { type: 'turn_usage', payload: { input_tokens: 120, output_tokens: 40 } },
        { type: 'message_complete', payload: {} },
      ]
    },
  })
  try {
    const res = await handleChatCompletions({
      body: {
        model: 'smart',
        stream: true,
        tools: [fnTool('Write')],
        messages: [{ role: 'user', content: 'Build a voxel village' }],
      },
      outpostMgr: directMgr(f),
      sessions: createSessionStore(),
      options: { identity: 'cont-resume-acct', log: () => {} },
    })
    assert.equal(res.status, 200)
    const events = await readSse(res)
    assert.ok(!events.some((e) => e.error), 'no error chunk emitted to the client')
    const calls = events.flatMap((e) => e.choices?.[0]?.delta?.tool_calls ?? [])
    assert.equal(calls.length, 1)
    assert.equal(calls[0].function.name, 'Write')
    assert.deepEqual(JSON.parse(calls[0].function.arguments), { file_path: 'scene.js', content: 'ok' })
    const reasoning = events.map((e) => e.choices?.[0]?.delta?.reasoning_content ?? '').join('')
    assert.ok(reasoning.includes('Upstream stream interrupted'), 'surfaces a reasoning note when resuming')
    assert.equal(f.state.userMessages.length, 2, 'sent original turn plus one continuation')
    assert.equal(f.state.stopGenerations.length, 1, 'sent stop_generation to drain stale tail before continuing')
    assert.equal(
      f.state.userMessages[1].payload.thread_id,
      f.state.userMessages[0].payload.thread_id,
      'continuation reuses the exact same thread_id',
    )
    assert.ok(
      f.state.userMessages[1].payload.text.includes('observation tower'),
      'continuation carries the tail of captured reasoning',
    )
  } finally {
    await f.close()
  }
})

test('mid-stream continuation does not trigger before reasoning, after visible text, or when streamContinuations=0', async () => {
  // 1) Fast "Something went wrong" with zero reasoning (e.g. plan-gating) must fail immediately.
  {
    const f = await startFakeQuick({
      script: () => [{ type: 'error', payload: { message: 'Something went wrong — please try again.' } }],
    })
    try {
      const res = await handleChatCompletions({
        body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'cont-noreason-acct', log: () => {} },
      })
      assert.equal(res.status, 502)
      assert.equal(f.state.userMessages.length, 1)
    } finally {
      await f.close()
    }
  }
  // 2) Visible text already emitted to the client must not trigger an in-stream continuation.
  {
    const f = await startFakeQuick({
      script: () => [
        { type: 'thinking_delta', payload: { delta: 'thinking...' } },
        { type: 'text_delta', payload: { delta: 'Here is a visible answer that already streamed past the quota probe prefix.' } },
        { type: 'error', payload: { message: 'Something went wrong — please try again.' } },
      ],
    })
    try {
      const res = await handleChatCompletions({
        body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'cont-hastext-acct', log: () => {} },
      })
      const events = await readSse(res)
      assert.ok(events.some((e) => e.error), 'surfaces the error once visible text has already been emitted')
      assert.equal(f.state.userMessages.length, 1)
    } finally {
      await f.close()
    }
  }
  // 3) streamContinuations: 0 disables continuation even after reasoning.
  {
    const f = await startFakeQuick({
      script: () => [
        { type: 'thinking_delta', payload: { delta: 'deep reasoning...' } },
        { type: 'error', payload: { message: 'Something went wrong — please try again.' } },
      ],
    })
    try {
      const res = await handleChatCompletions({
        body: { model: 'smart', stream: true, messages: [{ role: 'user', content: 'hi' }] },
        outpostMgr: directMgr(f),
        sessions: createSessionStore(),
        options: { identity: 'cont-disabled-acct', streamContinuations: 0, log: () => {} },
      })
      const events = await readSse(res)
      assert.ok(events.some((e) => e.error), 'surfaces error when streamContinuations is 0')
      assert.equal(f.state.userMessages.length, 1)
    } finally {
      await f.close()
    }
  }
})

test('a long reasoning-only cutoff with no continuation left fails as a non-retryable 422 (#50)', async () => {
  const script = () => [
    { type: 'thinking_delta', payload: { delta: 'Still writing the HUD…' } },
    { type: 'error', payload: { message: 'Something went wrong — please try again.' } },
  ]
  const f = await startFakeQuick({ script })
  try {
    const run = (extra, stream) => handleChatCompletions({
      body: { model: 'smart', stream, messages: [{ role: 'user', content: 'build the whole game' }] },
      outpostMgr: directMgr(f),
      sessions: createSessionStore(),
      options: { identity: 'stall-acct', streamContinuations: 0, log: () => {}, ...extra },
    })
    const res = await run({ thinkOnlyStallMs: 0 }, false)
    assert.equal(res.status, 422)
    const body = await res.json()
    assert.equal(body.error.type, 'invalid_request_error')
    assert.match(body.error.message, /拆成更小的步骤/)

    const events = await readSse(await run({ thinkOnlyStallMs: 0 }, true))
    const err = events.find((e) => e.error)?.error
    assert.equal(err?.code, 422)

    const quick = await run({}, false)
    assert.equal(quick.status, 502, 'a short reasoning-only failure stays retryable')
  } finally {
    await f.close()
  }
})

test('volatile system prompt still breaks thread reuse by default, and resumes across all tiers with scopeStripPatterns', async () => {
  const stripPatterns = ['Current time:[^\\n]*', '/<git-status>[\\s\\S]*?<\\/git-status>/']
  const mainSys = (ts, git) => `You are the main coding agent.\nCurrent time: ${ts}\n<git-status>${git}</git-status>`
  const subSys = (ts) => `You are a read-only subagent.\nCurrent time: ${ts}`

  // 1. Default strict behavior: volatile timestamp forces a new thread
  {
    const sessions = createSessionStore()
    fake.state.userMessages.length = 0
    const send = (sys, msgs) => handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'system', content: sys }, ...msgs] },
      outpostMgr, sessions, options: { toolConvention: 'tag', identity: 'scope-default', sessionKey: 's-default', log: () => {} },
    })
    const r1 = await (await send(mainSys('10:00:00', 'clean'), [{ role: 'user', content: 'turn 1' }])).json()
    const r2 = await (await send(mainSys('10:00:05', 'dirty'), [
      { role: 'user', content: 'turn 1' },
      r1.choices[0].message,
      { role: 'user', content: 'turn 2' },
    ])).json()
    assert.ok(r2.choices[0].message.content)
    assert.notEqual(fake.state.userMessages[0].threadId, fake.state.userMessages[1].threadId, 'default scope must remain strict')
  }

  // 2. Opt-in scopeStripPatterns WITHOUT sessionKey: verifies Tier 1 (strict prefix chain)
  //    and Tier 2 (fuzzy anchor) genuinely match on their own, while the upstream
  //    custom_prompt keeps the real per-turn timestamp intact.
  {
    const sessions = createSessionStore()
    fake.state.userMessages.length = 0
    const send = (sys, msgs) => handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'system', content: sys }, ...msgs] },
      outpostMgr, sessions, options: {
        toolConvention: 'tag', identity: 'scope-strip-content', scopeStripPatterns: stripPatterns, log: () => {},
      },
    })
    // Turn 1
    const r1 = await (await send(mainSys('10:00:00', 'clean'), [{ role: 'user', content: 'turn 1' }])).json()
    const tid1 = fake.state.userMessages[0].threadId
    // Turn 2: strict prefix chain reuse despite changed timestamp + git status
    const r2 = await (await send(mainSys('10:01:00', 'M a.js'), [
      { role: 'user', content: 'turn 1' },
      r1.choices[0].message,
      { role: 'user', content: 'turn 2' },
    ])).json()
    assert.equal(fake.state.userMessages[1].threadId, tid1, 'strict prefix chain must reuse thread')
    assert.ok(fake.state.userMessages[1].payload.custom_prompt.includes('Current time: 10:01:00'), 'upstream prompt must keep real timestamp')
    // Turn 3: strict prefix chain builds enough history so turn 1 sits outside the 3-message tail window
    const r3 = await (await send(mainSys('10:02:00', 'M b.js'), [
      { role: 'user', content: 'turn 1' },
      r1.choices[0].message,
      { role: 'user', content: 'turn 2' },
      r2.choices[0].message,
      { role: 'user', content: 'turn 3' },
    ])).json()
    assert.equal(fake.state.userMessages[2].threadId, tid1, 'turn 3 strict prefix chain must reuse thread')
    // Turn 4: fuzzy anchor reuse (turn 1 pruned/rewritten, last 3 msgs + reply r3 intact, NO sessionKey)
    await (await send(mainSys('10:03:00', 'M c.js'), [
      { role: 'user', content: 'turn 1 (compacted)' },
      r1.choices[0].message,
      { role: 'user', content: 'turn 2' },
      r2.choices[0].message,
      { role: 'user', content: 'turn 3' },
      r3.choices[0].message,
      { role: 'user', content: 'turn 4' },
    ])).json()
    assert.equal(fake.state.userMessages[3].threadId, tid1, 'fuzzy anchor must reuse thread without sessionKey')
    assert.equal(fake.state.userMessages[3].payload.text, 'turn 4', 'fuzzy reuse must send only the delta')
  }

  // 3. Opt-in scopeStripPatterns WITH sessionKey: verifies Tier 3 (sessionKey fallback)
  //    resumes after full rewrite, while a multi-turn subagent under the same sessionKey
  //    stays isolated on its own thread.
  {
    const sessions = createSessionStore()
    fake.state.userMessages.length = 0
    const send = (sys, msgs) => handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'system', content: sys }, ...msgs] },
      outpostMgr, sessions, options: {
        toolConvention: 'tag', identity: 'scope-strip-sess', sessionKey: 's-strip', scopeStripPatterns: stripPatterns, log: () => {},
      },
    })
    await (await send(mainSys('10:00:00', 'clean'), [{ role: 'user', content: 'turn 1' }])).json()
    const tid1 = fake.state.userMessages[0].threadId
    await (await send(mainSys('10:03:00', 'M c.js'), [
      { role: 'user', content: 'compacted summary of turns 1-3' },
      { role: 'assistant', content: 'rewritten summary reply' },
      { role: 'user', content: 'turn 4' },
    ])).json()
    assert.equal(fake.state.userMessages[1].threadId, tid1, 'sessionKey fallback must reuse thread')
    // Multi-turn subagent (has an assistant message, so Tier 3 lookup runs) with a distinct
    // static system prompt must NOT reuse tid1 despite sharing the same sessionKey.
    await (await send(subSys('10:03:05'), [
      { role: 'user', content: 'inspect file' },
      { role: 'assistant', content: 'subagent initial note' },
      { role: 'user', content: 'summarize' },
    ])).json()
    assert.notEqual(fake.state.userMessages[2].threadId, tid1, 'multi-turn subagent must remain isolated on its own thread')
  }
})

test('scopeStripPatterns stabilizes default jsonMode tool sessions while preserving real upstream instructions', async () => {
  const f = await startFakeQuick({
    script: (p) => {
      if (p.text.includes('read a.txt')) {
        return [{ type: 'message_complete', payload: { text: '```json\n{"status":"need_tool","calls":[{"name":"Read","input":{"path":"a.txt"}}]}\n```' } }]
      }
      return [{ type: 'message_complete', payload: { text: 'done' } }]
    },
  })
  const mgr = {
    ensure: async () => ({
      outpostId: async () => 'outpost-json-scope',
      session: async () => ({ ws_host: f.wsHost, id_token: 'tok', actor_arn: 'arn:json', usable_until: Math.floor(Date.now() / 1000) + 600 }),
    }),
  }
  try {
    const sessions = createSessionStore()
    const tools = [{ type: 'function', function: { name: 'Read', description: 'Read a file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } } }]
    const sys = (ts) => `Working directory: /repo\n<user_instructions>Keep concise.\nCurrent time: ${ts}</user_instructions>`
    const send = (ts, messages) => handleChatCompletions({
      body: { model: 'smart', tools, messages: [{ role: 'system', content: sys(ts) }, ...messages] },
      outpostMgr: mgr, sessions,
      options: { identity: 'json-scope', sessionKey: 'json-sess', scopeStripPatterns: ['Current time:[^\\n]*'], log: () => {} },
    })
    const r1 = await (await send('10:00:00', [{ role: 'user', content: 'read a.txt' }])).json()
    const tid1 = f.state.userMessages[0].threadId
    const call = r1.choices[0].message.tool_calls?.[0]
    assert.ok(call?.id, 'jsonMode should emit a tool call')
    // Compacted follow-up answering the tool call with a changed timestamp hits Tier 3 on tid1
    const r2 = await (await send('10:01:00', [
      { role: 'user', content: 'compacted summary' },
      { role: 'assistant', content: 'rewritten call turn' },
      { role: 'tool', tool_call_id: call.id, content: 'file body' },
    ])).json()
    assert.equal(r2.choices[0].message.content, 'done')
    assert.equal(f.state.userMessages[1].threadId, tid1, 'jsonMode thread must reuse across volatile timestamp')
    assert.ok(f.state.userMessages[1].payload.custom_prompt.includes('Current time: 10:01:00'), 'upstream jsonMode prompt must keep real timestamp')
  } finally {
    await f.close()
  }
})

test('scopeHint stabilizes thread reuse across volatile prompts and isolates different hints under one sessionKey', async () => {
  const sessions = createSessionStore()
  fake.state.userMessages.length = 0
  const longBase = 'tenant/workspace/'.repeat(18)
  const mainHint = `${longBase}agent:main`
  const subHint = `${longBase}agent:sub`
  const send = (sys, msgs, scopeHint) => handleChatCompletions({
    body: { model: 'smart', messages: [{ role: 'system', content: sys }, ...msgs] },
    outpostMgr, sessions, options: {
      toolConvention: 'tag', identity: 'scope-hint-acct', sessionKey: 'shared-gw-sess', scopeHint, log: () => {},
    },
  })
  const r1 = await (await send('Main agent @ 10:00:00', [{ role: 'user', content: 'hello' }], mainHint)).json()
  const mainTid = fake.state.userMessages[0].threadId
  // Multi-turn subagent with a different >256-char scopeHint sharing the same prefix and sessionKey gets its own thread
  await (await send('Subagent @ 10:00:01', [
    { role: 'user', content: 'check' },
    { role: 'assistant', content: 'checking' },
    { role: 'user', content: 'report' },
  ], subHint)).json()
  const subTid = fake.state.userMessages[1].threadId
  assert.notEqual(subTid, mainTid)
  // Main agent continues with a completely changed system prompt but same scopeHint
  await (await send('Main agent @ 10:05:00 with new git status', [
    { role: 'user', content: 'hello' },
    r1.choices[0].message,
    { role: 'user', content: 'follow up' },
  ], mainHint)).json()
  assert.equal(fake.state.userMessages[2].threadId, mainTid)
  assert.ok(fake.state.userMessages[2].payload.custom_prompt.includes('10:05:00'))
})

test('plugin makeFetch forwards x-magpie-scope / x-quick-scope with precedence and honors scopeStripPatterns', async () => {
  const { _internal } = await import('../index.mjs')
  const sessions = createSessionStore()
  fake.state.userMessages.length = 0
  const quickFetch = _internal.makeFetch(outpostMgr, {
    toolConvention: 'tag', identityKey: 'plugin-scope', scopeHint: 'default-agent', log: () => {},
  }, sessions)
  const post = (headers, messages) => quickFetch('https://quick.aws.com/magpie-aws-quick/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json', ...headers },
    body: JSON.stringify({ model: 'smart', messages }),
  })
  // x-magpie-scope takes precedence over x-quick-scope and opts.scopeHint
  const r1 = await (await post(
    { 'x-magpie-session': 'p-sess', 'x-magpie-scope': 'main', 'x-quick-scope': 'fallback' },
    [{ role: 'system', content: 'sys ts=1' }, { role: 'user', content: 'hi' }],
  )).json()
  const tidMain = fake.state.userMessages[0].threadId
  // Blank x-magpie-scope falls through to x-quick-scope; matching 'main' reuses tidMain
  await (await post(
    { 'x-magpie-session': 'p-sess', 'x-magpie-scope': '   ', 'x-quick-scope': 'main' },
    [{ role: 'system', content: 'sys ts=2' }, { role: 'user', content: 'hi' }, r1.choices[0].message, { role: 'user', content: 'next' }],
  )).json()
  assert.equal(fake.state.userMessages[1].threadId, tidMain)
  // Missing scope headers fall back to opts.scopeHint ('default-agent'), isolated from 'main'
  await (await post(
    { 'x-magpie-session': 'p-sess' },
    [{ role: 'system', content: 'sys ts=3' }, { role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'user', content: 'c' }],
  )).json()
  assert.notEqual(fake.state.userMessages[2].threadId, tidMain)
})

test('createProxyServer forwards scope/session headers and parseScopeStripPatternsEnv handles edge cases', async () => {
  const { createProxyServer, parseScopeStripPatternsEnv } = await import('../bin/serve.mjs')

  assert.equal(parseScopeStripPatternsEnv(undefined), undefined)
  assert.equal(parseScopeStripPatternsEnv('   '), undefined)
  assert.deepEqual(parseScopeStripPatternsEnv('Current time:[^\\n]*'), ['Current time:[^\\n]*'])
  assert.deepEqual(parseScopeStripPatternsEnv('["a","b"]'), ['a', 'b'])
  assert.deepEqual(parseScopeStripPatternsEnv('[0]'), ['[0]'])
  assert.deepEqual(parseScopeStripPatternsEnv('[0-9]{4}'), ['[0-9]{4}'])
  assert.deepEqual(parseScopeStripPatternsEnv('"quoted"'), ['"quoted"'])
  assert.deepEqual(parseScopeStripPatternsEnv('{}'), ['{}'])

  const sessions = createSessionStore()
  fake.state.userMessages.length = 0
  const srv = createProxyServer({ options: { toolConvention: 'tag', identity: 'proxy-scope', scopeHint: 'default', log: () => {} }, outpostMgr, sessions })
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve))
  try {
    const port = srv.address().port
    const post = (headers, messages) => fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...headers },
      body: JSON.stringify({ model: 'smart', messages }),
    })
    const r1 = await (await post(
      { 'x-magpie-session': 'gw-1', 'x-magpie-scope': 'main', 'x-quick-scope': 'ignored' },
      [{ role: 'system', content: 'sys ts=1' }, { role: 'user', content: 'hi' }],
    )).json()
    const tid1 = fake.state.userMessages[0].threadId
    // Blank x-magpie-scope falls through to x-quick-scope
    await (await post(
      { 'x-magpie-session': 'gw-1', 'x-magpie-scope': '  ', 'x-quick-scope': 'main' },
      [{ role: 'system', content: 'sys ts=2' }, { role: 'user', content: 'hi' }, r1.choices[0].message, { role: 'user', content: 'next' }],
    )).json()
    assert.equal(fake.state.userMessages[1].threadId, tid1)
    // Multi-turn subagent under same x-magpie-session with distinct x-magpie-scope stays isolated
    await (await post(
      { 'x-magpie-session': 'gw-1', 'x-magpie-scope': 'subagent' },
      [{ role: 'system', content: 'sys ts=3' }, { role: 'user', content: 's1' }, { role: 'assistant', content: 's2' }, { role: 'user', content: 'subtask' }],
    )).json()
    assert.notEqual(fake.state.userMessages[2].threadId, tid1)
    // Missing header falls back to options.scopeHint ('default'), distinct from 'main' and 'subagent'
    await (await post(
      { 'x-magpie-session': 'gw-1' },
      [{ role: 'system', content: 'sys ts=4' }, { role: 'user', content: 'd1' }, { role: 'assistant', content: 'd2' }, { role: 'user', content: 'd3' }],
    )).json()
    assert.notEqual(fake.state.userMessages[3].threadId, tid1)
    assert.notEqual(fake.state.userMessages[3].threadId, fake.state.userMessages[2].threadId)
  } finally {
    await new Promise((resolve) => srv.close(resolve))
  }
})
