// URLs the UI may turn into links. They all come from the public profile (profile.json), never from model text.
export const normUrl = (u) => String(u || "").trim().replace(/[/#?]+$/, "").toLowerCase();

export function allowedUrlSet(profile) {
  const set = new Set();
  Object.values(profile?.links || {}).forEach((u) => set.add(normUrl(u)));
  (profile?.projects || []).forEach((p) => Object.values(p.links || {}).forEach((u) => set.add(normUrl(u))));
  return set;
}

/** Only plain http(s) URLs may become anchors (blocks javascript:, data:, etc.). */
export const isHttpUrl = (u) => /^https?:\/\/[^\s<>"']+$/i.test(String(u || ""));
