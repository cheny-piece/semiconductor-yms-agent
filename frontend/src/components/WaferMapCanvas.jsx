import React, { useEffect, useRef, useState } from "react";
import { ZoomIn, ZoomOut, RotateCcw } from "lucide-react";

const STATUS_LABEL = {
  0: "晶圆外空白",
  1: "良片 (Pass)",
  2: "失效 (Fail)",
};

export default function WaferMapCanvas({ waferMap, title, isDark }) {
  const canvasRef = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [hoverInfo, setHoverInfo] = useState(null);

  useEffect(() => {
    setHoverInfo(null);
  }, [waferMap]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !waferMap || !waferMap.length) return;
    const ctx = canvas.getContext("2d");
    const rows = waferMap.length;
    const cols = waferMap[0].length;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
    const size = Math.round(288 * zoom);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = isDark ? "#020617" : "#f1f5f9";
    ctx.fillRect(0, 0, size, size);

    const cellW = size / cols;
    const cellH = size / rows;
    const gap = zoom >= 1.2 ? 0.8 : 0.4;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = waferMap[r][c];
        if (v === 0) continue;
        ctx.fillStyle = v === 2 ? "#ef4444" : "#10b981";
        ctx.fillRect(
          c * cellW + gap * 0.5,
          r * cellH + gap * 0.5,
          Math.max(1, cellW - gap),
          Math.max(1, cellH - gap)
        );
      }
    }
  }, [waferMap, zoom, isDark]);

  const handleMouseMove = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !waferMap || !waferMap.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const cols = waferMap[0].length;
    const rows = waferMap.length;
    const c = Math.floor((x / rect.width) * cols);
    const r = Math.floor((y / rect.height) * rows);
    if (r >= 0 && r < rows && c >= 0 && c < cols) {
      setHoverInfo({ x: c, y: r, status: waferMap[r][c] });
    } else {
      setHoverInfo(null);
    }
  };

  return (
    <div className="bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {title || "晶圆缺陷热力图 (Wafer Map)"}
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {hoverInfo
              ? `Die (${hoverInfo.x}, ${hoverInfo.y}) · ${STATUS_LABEL[hoverInfo.status]}`
              : "鼠标悬停在晶圆图上可查看单颗 Die 坐标与良/废状态"}
          </p>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={zoom <= 0.75}
            onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed"
            title="缩小"
            aria-label="缩小晶圆图"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={zoom === 1}
            onClick={() => setZoom(1)}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed"
            title="重置缩放"
            aria-label="重置晶圆图缩放"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={zoom >= 2}
            onClick={() => setZoom((z) => Math.min(2, +(z + 0.25).toFixed(2)))}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed"
            title="放大"
            aria-label="放大晶圆图"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="flex justify-center items-center overflow-auto max-h-[340px] bg-slate-100 dark:bg-slate-950 rounded-lg p-2 border border-slate-200 dark:border-slate-800/80">
        {waferMap && waferMap.length ? (
          <canvas
            ref={canvasRef}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverInfo(null)}
            className="cursor-crosshair rounded"
          />
        ) : (
          <div className="h-64 flex items-center justify-center text-xs text-slate-500">
            请选择晶圆或上传 CSV 晶圆坐标
          </div>
        )}
      </div>

      <div className="flex items-center justify-center gap-5 mt-3 text-xs text-slate-600 dark:text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500 inline-block" />
          良片 (Pass)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-red-500 inline-block" />
          失效 (Fail)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-slate-200 dark:bg-slate-800 border border-slate-400 dark:border-slate-600 inline-block" />
          空白
        </span>
      </div>
    </div>
  );
}
