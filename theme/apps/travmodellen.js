/* Plint Terminal · Travmodellen. The page draws itself (oxylol/travmodellen-site) and calls the shared helpers on its
   own (Plint.num for its figures, Plint.strike when lights come on). All that is left to do here is to say where the
   strip goes: into the page's own header. No requests, no polling; fails silently. */
(function () {
  "use strict";
  var P = window.Plint;
  if (!P || typeof P !== "object") return;
  try {
    P.mount = ["header.tm-head"];
    /* the strip is put in place when the page changes: now that it knows where to go, give it one change */
    var nudge = document.createComment("");
    document.body.appendChild(nudge);
    document.body.removeChild(nudge);
  } catch (e) {}
})();
