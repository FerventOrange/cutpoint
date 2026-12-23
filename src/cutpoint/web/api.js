// JSON client for the cutpoint UI server. Every call carries the per-run session token, which
// `cutpoint ui` prints inside the startup URL (#t=<token>); it is kept in sessionStorage only.

const KEY = 'cutpoint-token';
const NO_TOKEN = 'This page has no session token. Open the complete URL printed by `cutpoint ui`.';
const BAD_TOKEN = 'The server rejected this session token. Open the complete URL printed by `cutpoint ui` again.';
// ui/app.py auth: the one 403 detail meaning the token is not this run's (a host/origin 403 differs)
const TOKEN_DETAIL = 'missing or wrong session token';
const EXPIRED = 'The Cutpoint server restarted or this link expired. Open the new link printed in the terminal.';

class ApiError extends Error {
  constructor(status, message, code = null, body = null) {
    super(message);
    this.status = status;
    this.code = code; // the server's machine-readable `code` of the error, when it sends one
    this.body = body; // the reply's JSON object, for its other fields (a delete's `partly_deleted`)
  }
}

/** Take the token from the URL fragment (then strip it), else from this tab's sessionStorage. */
function readToken() {
  const m = /^#t=([\w-]+)/.exec(location.hash);
  if (m) {
    sessionStorage.setItem(KEY, m[1]);
    history.replaceState(null, '', location.pathname + location.search);
  }
  return sessionStorage.getItem(KEY);
}

const token = readToken();

// Same-tab navigation to a fresh startup URL only changes the hash; reload so startup consumes it.
addEventListener('hashchange', () => {
  if (/^#t=[\w-]+/.test(location.hash)) location.reload();
});

// Set once the server rejects the token: every later call fails at once, without a request.
let expired = null;
let onExpired = () => {};

/** Call ``fn(error)`` once, when the server first rejects this page's session token. */
export function whenExpired(fn) {
  onExpired = fn;
}

let onPartlyDeleted = () => {};

/** Call ``fn(path, error)`` whenever the server refuses a request because its project is partly deleted (code ``partly_deleted``, #2067). */
export function whenPartlyDeleted(fn) {
  onPartlyDeleted = fn;
}

/** The readable message of an error response, its `code` (null when the server sent none) and its JSON object (else null). */
async function failure(r) {
  try {
    const j = await r.json();
    const d = j.detail ?? j.error ?? j;
    const code = typeof j.code === 'string' ? j.code : null;
    const body = j && typeof j === 'object' && !Array.isArray(j) ? j : null;
    if (typeof d === 'string') return { message: d, code, body };
    if (Array.isArray(d)) return { message: d.map((e) => e.msg ?? JSON.stringify(e)).join('; '), code, body };
    return { message: JSON.stringify(d), code, body };
  } catch {
    return { message: `${r.status} ${r.statusText}`.trim(), code: null, body: null };
  }
}

export async function api(path, { method = 'GET', body } = {}) {
  if (!token) throw new ApiError(401, NO_TOKEN);
  if (expired) throw expired;
  let r;
  try {
    r = await fetch(path, {
      method,
      headers: {
        ...(body !== undefined && { 'Content-Type': 'application/json' }),
        'X-Cutpoint-Token': token,
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Can't reach the cutpoint server. Is `cutpoint ui` still running?");
  }
  if (r.status === 403) {
    if ((await failure(r)).message !== TOKEN_DETAIL) throw new ApiError(403, BAD_TOKEN);
    if (!expired) {
      expired = new ApiError(403, EXPIRED);
      onExpired(expired);
    }
    throw expired;
  }
  if (!r.ok) {
    const { message, code, body: reply } = await failure(r);
    const err = new ApiError(r.status, message, code, reply);
    if (code === 'partly_deleted') onPartlyDeleted(path, err);
    throw err;
  }
  return r.status === 204 ? null : r.json();
}

/** Validate the token and fetch the style names; call once at startup. */
export const startSession = () => api('/api/session');
