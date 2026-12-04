// Managed Agents session events -> the NDJSON lines CNC Studio's chat already reads from /api/chat
// (server.js handleChat, public/js/claude.js streamTurn). Pure: no I/O, no SDK.
//
// One relay per /api/agent request, i.e. one turn of the browser's send loop:
//   const relay = createRelay({ model });            // the session's resolved model
//   relay.expect(sendResponse.data.map((e) => e.id)); // after every events.send
//   for await (const ev of stream) { const { emit, done } = relay.onEvent(ev); write(emit); if (done) break; }
//
// Done rule: the stream can replay a stale session.status_idle (after >70 s idle it first shows the idle the
// session was in), so an idle is ignored while any expected id has not been echoed on the stream yet. After the
// last echo the first idle ends the turn. Exceptions: an idle `requires_action` naming a custom tool use seen on
// this stream (the browser must run it before a queued message can be processed), `budget_reached` (nothing more
// will run), and an idle after a session.error on this stream. Without any expect() call nothing is pending.

const BUDGET_MESSAGE = 'This chat reached its spending cap. A new message starts a new chat.';

// session.error `error.type` -> [status, kind] in the protocol's error line
const ERROR_KINDS = {
  model_overloaded_error: [529, 'overloaded'],
  model_rate_limited_error: [429, 'rate_limit'],
  model_request_failed_error: [502, 'server'],
  billing_error: [402, 'billing'],
};

const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : 0);

function messageText(content) {
  if (!Array.isArray(content)) return '';
  return content.filter((b) => b && b.type === 'text' && typeof b.text === 'string').map((b) => b.text).join('');
}

// what an agent_tool line shows: the file a read opens, the pattern a glob or grep looks for
function toolTarget(input) {
  if (!input || typeof input !== 'object') return '';
  const v = input.file_path ?? input.pattern ?? input.path ?? '';
  return typeof v === 'string' ? v : JSON.stringify(v);
}

export function createRelay({ model } = {}) {
  let started = false;
  let done = false;
  let next = 0; // block index
  const content = [];
  const usage = { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
  const expected = new Set();
  const echoed = new Set();
  const customUses = new Set();
  const texts = new Map(); // agent.message id -> { i, shown, open, block }
  const thoughts = new Map(); // agent.thinking id -> { i, open }
  const agentTools = new Map(); // agent.tool_use id -> { i, open }
  let sessionError = null; // the last session.error on this stream not followed by a good model request

  const pending = () => {
    for (const id of expected) if (!echoed.has(id)) return true;
    return false;
  };

  function expect(eventIds) {
    for (const id of eventIds || []) if (typeof id === 'string' && id) expected.add(id);
  }

  function onEvent(ev) {
    const out = [];
    if (done || !ev || typeof ev !== 'object') return { emit: out, done };
    const emit = (o) => {
      if (!started) { started = true; out.push({ t: 'start', model }); }
      out.push(o);
    };

    const openText = (id) => {
      let e = texts.get(id);
      if (e) return e;
      e = { i: next++, shown: '', open: true, block: null };
      texts.set(id, e);
      emit({ t: 'block_start', i: e.i, type: 'text' });
      return e;
    };
    // a preview that ended without its buffered message (interrupt, failed request): keep what was shown
    const closeText = (e) => {
      if (!e.open) return;
      e.open = false;
      emit({ t: 'block_stop', i: e.i });
      if (e.shown) { e.block = { type: 'text', text: e.shown }; content.push(e.block); }
    };
    const openThought = (id) => {
      let e = thoughts.get(id);
      if (e) return e;
      e = { i: next++, open: true };
      thoughts.set(id, e);
      emit({ t: 'block_start', i: e.i, type: 'thinking' });
      return e;
    };
    const closeThought = (e) => {
      if (!e.open) return;
      e.open = false;
      emit({ t: 'block_stop', i: e.i });
    };
    const closePreviews = () => {
      for (const e of texts.values()) closeText(e);
      for (const e of thoughts.values()) closeThought(e);
    };
    const closeAll = () => {
      closePreviews();
      for (const e of agentTools.values()) if (e.open) { e.open = false; emit({ t: 'block_stop', i: e.i }); }
    };
    const finish = (stopReason, stopDetails, id) => {
      closeAll();
      emit({
        t: 'final',
        message: { id: id || null, model, role: 'assistant', content, stop_reason: stopReason, stop_details: stopDetails ?? null, usage: { ...usage } },
      });
      done = true;
    };
    const fail = (status, kind, message) => {
      closeAll();
      emit({ t: 'error', status, kind, message });
      done = true;
    };
    const failFromSessionError = (fallback) => {
      const err = sessionError || {};
      const [status, kind] = ERROR_KINDS[err.type] || [500, 'agent'];
      fail(status, kind, err.message ? `The Console agent hit an error: ${err.message}` : fallback);
    };

    const type = ev.type;
    switch (type) {
      case 'session.status_running':
        if (!started) { started = true; out.push({ t: 'start', model }); }
        break;

      case 'event_start': {
        const id = ev.event?.id;
        if (!id) break;
        if (ev.event.type === 'agent.message') openText(id);
        else if (ev.event.type === 'agent.thinking') openThought(id);
        break;
      }

      case 'event_delta': {
        const c = ev.delta?.content;
        if (!ev.event_id || !c || c.type !== 'text' || typeof c.text !== 'string' || !c.text) break;
        const e = openText(ev.event_id);
        if (!e.open) break;
        e.shown += c.text;
        emit({ t: 'delta', i: e.i, kind: 'text', v: c.text });
        break;
      }

      case 'agent.message': {
        const full = messageText(ev.content);
        let e = texts.get(ev.id);
        if (!e) {
          if (!full) break;
          e = openText(ev.id);
        }
        if (e.open) {
          e.open = false;
          if (full.startsWith(e.shown)) {
            // the preview is a prefix (deltas may have been shed): send only what it lacks
            const rest = full.slice(e.shown.length);
            if (rest) emit({ t: 'delta', i: e.i, kind: 'text', v: rest });
            emit({ t: 'block_stop', i: e.i });
          } else {
            // not a prefix (never seen; the docs promise a prefix): show the authoritative text in its own block
            emit({ t: 'block_stop', i: e.i });
            const j = next++;
            emit({ t: 'block_start', i: j, type: 'text' });
            if (full) emit({ t: 'delta', i: j, kind: 'text', v: full });
            emit({ t: 'block_stop', i: j });
          }
          e.shown = full;
          if (full) { e.block = { type: 'text', text: full }; content.push(e.block); }
        } else if (full.length > e.shown.length && full.startsWith(e.shown)) {
          // the buffered message came after its preview was closed by a failed request
          const j = next++;
          emit({ t: 'block_start', i: j, type: 'text' });
          emit({ t: 'delta', i: j, kind: 'text', v: full.slice(e.shown.length) });
          emit({ t: 'block_stop', i: j });
          e.shown = full;
          if (e.block) e.block.text = full; else { e.block = { type: 'text', text: full }; content.push(e.block); }
        }
        break;
      }

      case 'agent.thinking':
        if (ev.id) closeThought(openThought(ev.id));
        break;

      case 'agent.tool_use': {
        if (!ev.id || agentTools.has(ev.id)) break;
        const e = { i: next++, open: true };
        agentTools.set(ev.id, e);
        emit({ t: 'block_start', i: e.i, type: 'agent_tool', name: ev.name, id: ev.id, v: toolTarget(ev.input) });
        break;
      }

      case 'agent.tool_result': {
        const e = agentTools.get(ev.tool_use_id);
        if (!e || !e.open) break;
        if (ev.is_error) emit({ t: 'delta', i: e.i, kind: 'text', v: 'failed' });
        e.open = false;
        emit({ t: 'block_stop', i: e.i });
        break;
      }

      case 'agent.custom_tool_use': {
        if (!ev.id || customUses.has(ev.id)) break;
        customUses.add(ev.id);
        const input = ev.input && typeof ev.input === 'object' ? ev.input : {};
        const i = next++;
        emit({ t: 'block_start', i, type: 'tool_use', name: ev.name, id: ev.id });
        emit({ t: 'delta', i, kind: 'input', v: JSON.stringify(input) });
        emit({ t: 'block_stop', i });
        content.push({ type: 'tool_use', id: ev.id, name: ev.name, input });
        break;
      }

      case 'span.model_request_end': {
        const u = ev.model_usage || {};
        usage.input_tokens += num(u.input_tokens);
        usage.output_tokens += num(u.output_tokens);
        usage.cache_read_input_tokens += num(u.cache_read_input_tokens);
        usage.cache_creation_input_tokens += num(u.cache_creation_input_tokens);
        if (!ev.is_error) sessionError = null;
        // the buffered message comes before this on a good request; anything still open was cut off
        closePreviews();
        break;
      }

      case 'session.error':
        sessionError = ev.error && typeof ev.error === 'object' ? ev.error : { message: String(ev.error ?? 'unknown error') };
        break;

      case 'session.status_idle': {
        const reason = ev.stop_reason?.type;
        if (reason === 'budget_reached') { fail(402, 'budget', BUDGET_MESSAGE); break; }
        if (reason === 'requires_action') {
          const ids = Array.isArray(ev.stop_reason.event_ids) ? ev.stop_reason.event_ids : [];
          if (pending() && !ids.some((id) => customUses.has(id))) break; // stale
          finish('tool_use', null, ev.id);
          break;
        }
        const freshError = sessionError && sessionError.retry_status?.type !== 'retrying';
        if (pending() && !freshError) break; // stale
        if (reason === 'retries_exhausted') { failFromSessionError('The Console agent stopped after repeated errors. Try again in a moment.'); break; }
        if (sessionError) { failFromSessionError('The Console agent hit an error.'); break; }
        if (reason === 'end_turn') { finish('end_turn', null, ev.id); break; }
        if (reason === 'refusal') { finish('refusal', ev.stop_details ?? null, ev.id); break; }
        fail(500, 'agent', `The Console agent stopped (${reason || 'no reason given'}).`);
        break;
      }

      case 'session.status_terminated':
      case 'session.deleted': {
        const why = sessionError?.message ? `: ${sessionError.message}` : '';
        fail(410, 'terminated', `The Console agent's session ended${why}. A new message starts a new chat.`);
        break;
      }

      default:
        // echoes of what we sent count for the done rule; everything else (session.thread_status_*,
        // session.usage, session.updated, session.status_rescheduled, span.model_request_start,
        // agent.thread_context_compacted, ...) shows nothing
        if (typeof type === 'string' && (type.startsWith('user.') || type === 'system.message') && ev.id) echoed.add(ev.id);
        break;
    }
    return { emit: out, done };
  }

  return { expect, onEvent };
}
