import React from "react";
import { splitInlineBoldSegments } from "./formatText.js";

export function InlineBoldText({ text, className = "" }) {
  const segments = splitInlineBoldSegments(text);
  return (
    <span className={className}>
      {segments.map((seg, idx) =>
        seg.bold ? (
          <strong key={idx} className="font-semibold text-slate-900 dark:text-slate-100">
            {seg.text}
          </strong>
        ) : (
          <React.Fragment key={idx}>{seg.text}</React.Fragment>
        )
      )}
    </span>
  );
}
