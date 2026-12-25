// End-to-end: a conversation too large for one 60KB frame must reach the model
// with an archive pointer instead of a bare "N omitted" line — but only when
// the archive is switched on.
//
// The archive writes the user's own content to disk, so it is opt-in:
//   clipArchive        write the clip file and point at it   (default: off)
//   clipArchiveUpload  also upload it as a thread attachment  (default: off)
import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, existsSync, readFileSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { startFakeQuick } from './helpers/fake-quick.mjs'
import { handleChatCompletions } from '../lib/handler.mjs'
import { createSessionStore } from '../lib/sessions.mjs'
import { frameBytes, UPSTREAM_TEXT_LIMIT } from '../lib/translate.mjs'

let fake
let outpostMgr
let clipRoot

before(async () => {
  clipRoot = mkdtempSync(path.join(tmpdir(), 'quick-clips-'))
  process.env.MAGPIE_QUICK_CLIP_DIR = clipRoot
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

after(async () => {
  await fake?.close()
  delete process.env.MAGPIE_QUICK_CLIP_DIR
  rmSync(clipRoot, { recursive: true, force: true })
})

const history = () => ([
  { role: 'user', content: 'build a passing v19 and verify it before committing' },
  ...Array.from({ length: 15 }, (_, i) => ({ role: 'assistant', content: `step ${i}: ` + 'D'.repeat(4000) })),
  { role: 'user', content: 'continue' },
])

const tools = [{ type: 'function', function: { name: 'exec_command', description: 'run', parameters: { type: 'object', properties: { cmd: { type: 'string' } } } } }]

const send = async (options) => {
  fake.state.userMessages.length = 0
  const res = await handleChatCompletions({
    body: { model: 'smart', messages: history(), tools },
    outpostMgr,
    options: { toolConvention: 'json', identity: 'clip-test', ...options },
  })
  await res.text()
  return fake.state.userMessages[0].payload
}

const clips = () => (existsSync(path.join(clipRoot, 'threads'))
  ? readdirSync(path.join(clipRoot, 'threads')).filter((f) => f.endsWith('.md'))
  : [])

test('without clipArchive nothing is written and the bare marker stays', async () => {
  const sent = await send({})
  assert.ok(sent, 'a user_message must have been sent')
  assert.match(sent.text, /earlier message\(s\) omitted/)
  assert.doesNotMatch(sent.text, /Full text on disk:/, 'the default path must not point at a file')
  assert.doesNotMatch(sent.text, /omitted for transport size/)
  assert.deepEqual(clips(), [], 'the default path must not write the conversation to disk')
})

test('clipArchive writes the dropped turns and points at them', async () => {
  const sent = await send({ clipArchive: true })
  assert.ok(sent, 'a user_message must have been sent')
  assert.match(sent.text, /earlier message\(s\) omitted for transport size/)
  assert.match(sent.text, /Full text on disk: /)
  assert.match(sent.text, /not treat this conversation as new or misdirected/i)
  assert.equal(sent.text.includes('earlier message(s) omitted]'), false, 'bare marker must be replaced')

  const file = sent.text.match(/Full text on disk: (.+)/)[1].trim()
  assert.ok(existsSync(file), `archive file missing: ${file}`)
  const body = readFileSync(file, 'utf8')
  assert.match(body, /clipped conversation/)
  assert.ok(body.includes('D'.repeat(4000)), 'dropped turns are archived verbatim')
  assert.equal(sent.attachments, undefined, 'the upload is a separate opt-in')
})

test('clipArchiveUpload asks for the attachment, and a failed upload is not fatal', async () => {
  const real = globalThis.fetch
  let attempted = 0
  globalThis.fetch = async (url, init) => {
    if (String(url).includes('upload-attachment')) { attempted++; throw new Error('upload blocked in test') }
    return real(url, init)
  }
  try {
    const sent = await send({ clipArchive: true, clipArchiveUpload: true })
    assert.ok(attempted > 0, 'the upload must be attempted when clipArchiveUpload is on')
    assert.match(sent.text, /Full text on disk: /, 'the local path survives a failed upload')
  } finally {
    globalThis.fetch = real
  }
})

test('the frame stays inside the transport budget', async () => {
  const sent = await send({ clipArchive: true })
  assert.ok(Buffer.byteLength(sent.text) < 60 * 1024, `frame is ${Buffer.byteLength(sent.text)} bytes`)
})

test('clipArchive leaves a transcript that fits untouched (no reserve held back)', async () => {
  const small = async (options) => {
    fake.state.userMessages.length = 0
    const res = await handleChatCompletions({
      body: { model: 'smart', messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'user', content: 'c' }], tools },
      outpostMgr,
      options: { toolConvention: 'json', identity: 'clip-test-small', ...options },
    })
    await res.text()
    return fake.state.userMessages[0].payload.text
  }
  const before = clips().length
  assert.equal(await small({ clipArchive: true }), await small({}))
  assert.equal(clips().length, before, 'nothing is written when nothing was dropped')
})

// --- single oversized tool result / user turn (not the multi-drop path above) ---

const oneBigTool = () => ([
  { role: 'user', content: 'run the build and show me the full log' },
  { role: 'assistant', content: 'running it now' },
  { role: 'tool', name: 'exec_command', content: 'L'.repeat(90000) },
  { role: 'user', content: 'what happened' },
])

const sendWith = async (messages, options) => {
  fake.state.userMessages.length = 0
  const res = await handleChatCompletions({
    body: { model: 'smart', messages, tools },
    outpostMgr,
    options: { toolConvention: 'json', identity: 'clip-single-test', ...options },
  })
  await res.text()
  return fake.state.userMessages[0].payload
}

test('without clipArchive, a single oversized tool result still gets the old middle-omitted marker', async () => {
  const sent = await sendWith(oneBigTool(), { toolConvention: 'tag' })
  assert.match(sent.text, /middle omitted to fit Quick's frame/)
  assert.doesNotMatch(sent.text, /archived verbatim/)
})

test('clipArchive archives a single oversized tool result verbatim and points at it, without touching the multi-drop path', async () => {
  const sent = await sendWith(oneBigTool(), { clipArchive: true, toolConvention: 'tag' })
  assert.match(sent.text, /archived verbatim/)
  assert.match(sent.text, /Full text on disk: /)
  assert.doesNotMatch(sent.text, /earlier message\(s\) omitted for transport size/, 'this is the single-item path, not the multi-drop one')
  // `tools` here is the raw OpenAI-style tool-definition list (objects, not
  // bare names) — the note must name the reader tool, not stringify the object.
  assert.match(sent.text, /`exec_command`/, 'the archive note must name the reader tool')
  assert.doesNotMatch(sent.text, /\[object Object\]/, 'raw tool-definition objects must never be stringified directly')
  const file = sent.text.match(/Full text on disk: (\S+)/)[1]
  assert.ok(existsSync(file), `archive file missing: ${file}`)
  assert.ok(readFileSync(file, 'utf8').includes('L'.repeat(90000)), 'the full tool result must be archived verbatim')
})

test('clipArchive also archives a single oversized user turn verbatim', async () => {
  const big = 'U'.repeat(50000)
  const sent = await sendWith([{ role: 'user', content: 'short start' }, { role: 'assistant', content: 'ok' }, { role: 'user', content: big }], { clipArchive: true })
  assert.match(sent.text, /archived verbatim/)
  const file = sent.text.match(/Full text on disk: (\S+)/)[1]
  assert.ok(readFileSync(file, 'utf8').includes(big))
})

test('the single-item frame still stays inside the transport budget', async () => {
  const sent = await sendWith(oneBigTool(), { clipArchive: true, toolConvention: 'tag' })
  assert.ok(Buffer.byteLength(sent.text) < 60 * 1024, `frame is ${Buffer.byteLength(sent.text)} bytes`)
})

test('clipArchive archives a single oversized fresh tool result in default jsonMode (not silently sliced to 12KB)', async () => {
  const sent = await sendWith(oneBigTool(), { clipArchive: true })
  assert.match(sent.text, /archived verbatim/)
  assert.match(sent.text, /Full text on disk: /)
  assert.match(sent.text, /`exec_command`/)
  const file = sent.text.match(/Full text on disk: (\S+)/)[1]
  assert.ok(existsSync(file), `archive file missing: ${file}`)
  assert.ok(readFileSync(file, 'utf8').includes('L'.repeat(90000)), 'the full tool result must be archived verbatim in jsonMode')
  assert.ok(Buffer.byteLength(sent.text) < 60 * 1024, `frame is ${Buffer.byteLength(sent.text)} bytes`)
})

test('clipArchive in jsonMode leaves stale oversized tool results alone (sliced, not archived)', async () => {
  const before = clips().length
  const sent = await sendWith([
    { role: 'user', content: 'run the build' },
    { role: 'assistant', content: 'running it' },
    { role: 'tool', name: 'exec_command', content: 'S'.repeat(30000) },
    { role: 'assistant', content: 'build finished' },
    { role: 'user', content: 'thanks' },
  ], { clipArchive: true })
  assert.doesNotMatch(sent.text, /archived verbatim/)
  assert.equal(clips().length, before, 'stale tool result in jsonMode must not be archived')
})

// --- hybrid mode: clipArchive + splitContext ---

const ackScript = (payload) => {
  const m = /Reply only with (STORED-\d+)/.exec(payload.text || '')
  const text = m ? m[1] : 'done'
  return [{ type: 'text_delta', payload: { delta: text } }, { type: 'message_complete', payload: { text } }]
}

const hybridMgr = (server) => ({
  ensure: async () => ({
    outpostId: async () => 'outpost-test-1',
    session: async () => ({
      ws_host: server.wsHost, id_token: 'test-token', actor_arn: 'arn:test',
      provider: 'social', aws_account_id: '123456789012', usable_until: Math.floor(Date.now() / 1000) + 600,
    }),
  }),
})

test('hybrid: clipArchive + splitContext archives long history in a single frame when the latest turn fits', async () => {
  const server = await startFakeQuick({ script: ackScript })
  try {
    const before = clips().length
    const messages = [
      { role: 'user', content: 'opening task' },
      ...Array.from({ length: 18 }, (_, i) => ({ role: 'assistant', content: `old turn ${i}: ` + 'H'.repeat(4000) })),
      { role: 'user', content: 'short follow-up question' },
    ]
    const res = await handleChatCompletions({
      body: { model: 'smart', messages, tools },
      outpostMgr: hybridMgr(server),
      options: { clipArchive: true, splitContext: true, identity: 'hybrid-short-latest' },
    })
    assert.equal(res.status, 200)
    await res.text()
    const frames = server.state.userMessages.map((m) => m.payload)
    assert.equal(frames.length, 1, 'old history must be archived rather than split into STORED-N frames')
    assert.ok(frameBytes(frames[0].thread_id, frames[0]) <= UPSTREAM_TEXT_LIMIT)
    assert.match(frames[0].text, /earlier message\(s\) omitted for transport size|Full text on disk:/)
    assert.ok(frames[0].text.includes('short follow-up question'))
    assert.ok(clips().length > before, 'dropped older history must be archived to disk')
  } finally { await server.close() }
})

test('hybrid: clipArchive + splitContext archives older history and fragments only an oversized latest turn', async () => {
  const server = await startFakeQuick({ script: ackScript })
  try {
    const messages = [
      { role: 'user', content: 'opening task' },
      ...Array.from({ length: 15 }, (_, i) => ({ role: 'assistant', content: `step ${i}: ` + 'D'.repeat(4000) })),
      { role: 'user', content: 'E'.repeat(90000) },
    ]
    const res = await handleChatCompletions({
      body: { model: 'smart', messages, tools },
      outpostMgr: hybridMgr(server),
      options: { clipArchive: true, splitContext: true, identity: 'hybrid-oversized-latest' },
    })
    assert.equal(res.status, 200)
    await res.text()
    const frames = server.state.userMessages.map((m) => m.payload)
    assert.ok(frames.length > 1, 'oversized latest turn must fragment via STORED-N')
    for (const f of frames) assert.ok(frameBytes(f.thread_id, f) <= UPSTREAM_TEXT_LIMIT)
    const joined = frames.map((f) => f.text).join('')
    assert.match(joined, /earlier message\(s\) omitted for transport size|Full text on disk:/)
    assert.ok(joined.includes('E'.repeat(200)), 'oversized latest turn must arrive whole across fragments')
    const archived = clips().map((f) => readFileSync(path.join(clipRoot, 'threads', f), 'utf8')).join('')
    assert.ok(archived.includes('D'.repeat(4000)), 'dropped older history must be archived verbatim')
  } finally { await server.close() }
})

test('hybrid: clipArchive + splitContext keeps a multi-block latest turn intact on a reused thread', async () => {
  const server = await startFakeQuick({ script: ackScript })
  try {
    const sessions = createSessionStore()
    const messages = [{ role: 'user', content: 'inspect two logs' }]
    const sendTurn = () => handleChatCompletions({
      sessions,
      body: { model: 'smart', messages, tools },
      outpostMgr: hybridMgr(server),
      options: { toolConvention: 'json', clipArchive: true, splitContext: true, identity: 'hybrid-reuse-multiblock' },
    })
    const first = await sendTurn()
    assert.equal(first.status, 200)
    messages.push(
      (await first.json()).choices[0].message,
      { role: 'tool', name: 'exec_command', content: 'TOOL_START_' + 'T'.repeat(70000) + '_TOOL_END' },
      { role: 'user', content: 'please summarize the log above' },
    )
    const second = await sendTurn()
    assert.equal(second.status, 200)
    await second.text()
    const turn2 = server.state.userMessages.slice(1)
    assert.ok(turn2.length > 1, 'oversized multi-block delta must fragment via STORED-N')
    assert.equal(turn2[0].threadId, server.state.userMessages[0].threadId, 'must reuse existing thread')
    for (const m of turn2) assert.ok(frameBytes(m.payload.thread_id, m.payload) <= UPSTREAM_TEXT_LIMIT)
    const joined = turn2.map((m) => m.payload.text).join('')
    assert.doesNotMatch(joined, /earlier message\(s\) omitted/, 'must not silently drop earlier blocks of the latest turn')
    assert.ok(joined.includes('TOOL_START_') && joined.includes('_TOOL_END'), 'tool output block must survive whole')
    assert.ok(joined.includes('please summarize the log above'), 'trailing user block must survive whole')
  } finally { await server.close() }
})

test('hybrid: clipArchive + splitContext keeps parallel fresh tool results intact while archiving older history', async () => {
  const server = await startFakeQuick({ script: ackScript })
  try {
    const messages = [
      { role: 'user', content: 'opening task' },
      ...Array.from({ length: 15 }, (_, i) => ({ role: 'assistant', content: `old step ${i}: ` + 'P'.repeat(4000) })),
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { id: 'c1', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"a"}' } },
          { id: 'c2', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"b"}' } },
        ],
      },
      { role: 'tool', tool_call_id: 'c1', name: 'exec_command', content: 'FIRST_START_' + 'A'.repeat(40000) + '_FIRST_END' },
      { role: 'tool', tool_call_id: 'c2', name: 'exec_command', content: 'SECOND_START_' + 'B'.repeat(40000) + '_SECOND_END' },
    ]
    const res = await handleChatCompletions({
      body: { model: 'smart', messages, tools },
      outpostMgr: hybridMgr(server),
      options: { toolConvention: 'tag', clipArchive: true, splitContext: true, identity: 'hybrid-parallel-tools' },
    })
    assert.equal(res.status, 200)
    await res.text()
    const frames = server.state.userMessages.map((m) => m.payload)
    assert.ok(frames.length > 1, 'parallel oversized fresh tool results must fragment via STORED-N')
    for (const f of frames) assert.ok(frameBytes(f.thread_id, f) <= UPSTREAM_TEXT_LIMIT)
    const joined = frames.map((f) => f.text).join('')
    assert.match(joined, /earlier message\(s\) omitted for transport size|Full text on disk:/)
    assert.ok(joined.includes('FIRST_START_') && joined.includes('_FIRST_END'), 'first parallel fresh tool result must not be dropped as old history')
    assert.ok(joined.includes('SECOND_START_') && joined.includes('_SECOND_END'), 'second parallel fresh tool result must survive whole')
  } finally { await server.close() }
})

test('hybrid: clipArchive + splitContext slices stale oversized tool results in jsonMode to stay in one frame', async () => {
  const server = await startFakeQuick({ script: ackScript })
  try {
    const before = clips().length
    const messages = [
      { role: 'user', content: 'run build' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"make"}' } }] },
      { role: 'tool', tool_call_id: 'c1', name: 'exec_command', content: 'S'.repeat(65000) },
      { role: 'assistant', content: 'build succeeded' },
      { role: 'user', content: 'great, what next?' },
    ]
    const res = await handleChatCompletions({
      body: { model: 'smart', messages, tools },
      outpostMgr: hybridMgr(server),
      options: { toolConvention: 'json', clipArchive: true, splitContext: true, identity: 'hybrid-json-stale-tool' },
    })
    assert.equal(res.status, 200)
    await res.text()
    const frames = server.state.userMessages.map((m) => m.payload)
    assert.equal(frames.length, 1, 'stale tool result in jsonMode must slice instead of triggering STORED-N')
    assert.ok(frameBytes(frames[0].thread_id, frames[0]) <= UPSTREAM_TEXT_LIMIT)
    assert.ok(frames[0].text.includes('great, what next?'))
    assert.equal(clips().length, before, 'stale tool result must not be archived as an oversized block')
  } finally { await server.close() }
})
