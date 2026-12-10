import { useEffect } from "react";

import { pendingApproval, useConsole } from "./store";

/** The console's keys, as the help list shows them. */
export const SHORTCUTS: [string, string][] = [
  ["Space", "pause or resume the run"],
  ["← →", "step the replay (Shift: 10 ticks)"],
  ["L", "back to live"],
  ["A / R", "approve or reject the oldest request"],
  ["Esc", "close the site panel"],
];

const TYPING = new Set(["INPUT", "SELECT", "TEXTAREA"]);

/** Keyboard control of the run, for presenting without hunting for buttons. */
export function useShortcuts() {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      // A control that already handled the key (a site row on Enter or Space) wins.
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (target && (TYPING.has(target.tagName) || target.isContentEditable)) return;
      const s = useConsole.getState();
      switch (event.key) {
        case " ":
          // Space on a focused button presses that button instead.
          if (s.phase !== "live" || target?.tagName === "BUTTON") return;
          s.setPaused(!s.paused);
          break;
        case "ArrowLeft":
        case "ArrowRight": {
          if (s.frames.length < 2) return;
          const step = (event.shiftKey ? 10 : 1) * (event.key === "ArrowLeft" ? -1 : 1);
          s.seek((s.cursor ?? s.frames.length - 1) + step);
          break;
        }
        case "l":
        case "L":
          if (s.cursor === null) return;
          s.seek(null);
          break;
        case "a":
        case "A":
        case "r":
        case "R": {
          const request = pendingApproval(s);
          if (!request) return;
          s.decide(request.request_id, event.key.toLowerCase() === "a");
          break;
        }
        case "Escape":
          if (!s.selected) return;
          s.select(null);
          break;
        default:
          return;
      }
      event.preventDefault();
    };
    // A mouse click leaves the clicked button or row focused, and Space on it would press
    // it again (start, stop or inject a second time) instead of pausing. So after a mouse
    // click, let go of focus; keyboard users who Tab to a control keep it (detail 0).
    const onClick = (event: MouseEvent) => {
      if (event.detail === 0) return;
      const focused = document.activeElement;
      if (focused instanceof HTMLElement && !TYPING.has(focused.tagName) && !focused.isContentEditable) {
        focused.blur();
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("click", onClick);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("click", onClick);
    };
  }, []);
}
