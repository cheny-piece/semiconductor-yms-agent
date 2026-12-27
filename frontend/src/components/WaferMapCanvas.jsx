import React, { useEffect, useRef, useState } from "react";
import { ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import {
  getWaferDimensions,
  isSameDie,
  moveDieCursor,
  pointToDieCoord,
  readDieStatus,
} from "../utils/waferInspect.js";

const STATUS_LABEL = {
  0: "晶圆外空白",
  1: "良片 (Pass)",
  2: "失效 (Fail)",
};

export default function WaferMapCanvas({ waferMap, title, isDark }) {
  const canvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [selectedDie, setSelectedDie] = useState(null);

  const dims = getWaferDimensions(waferMap);
  const activeDie = hoverInfo || selectedDie;
  const canvasSize = Math.round(288 * zoom);

  useEffect(() => {
    setHoverInfo(null);
    setSelectedDie(null);
  }, [waferMap]);

  // Base wafer map layer: only redraws when waferMap, zoom, or theme changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !dims.valid) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { rows, cols } = dims;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
    const size = canvasSize;
    const targetW = Math.round(size * dpr);
    const targetH = Math.round(size * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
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
        const v = readDieStatus(waferMap, r, c);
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
  }, [waferMap, dims.valid, dims.rows, dims.cols, zoom, canvasSize, isDark]);

  // Lightweight highlight overlay layer: O(1) clear + single strokeRect without reallocating high-DPI backing store on hover
  useEffect(() => {
    const overlay = overlayCanvasRef.current;
    if (!overlay || !dims.valid) return;
    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    const { rows, cols } = dims;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
    const size = canvasSize;
    const targetW = Math.round(size * dpr);
    const targetH = Math.round(size * dpr);
    if (overlay.width !== targetW || overlay.height !== targetH) {
      overlay.width = targetW;
      overlay.height = targetH;
      overlay.style.width = `${size}px`;
      overlay.style.height = `${size}px`;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);

    if (activeDie && activeDie.x >= 0 && activeDie.x < cols && activeDie.y >= 0 && activeDie.y < rows) {
      const cellW = size / cols;
      const cellH = size / rows;
      ctx.strokeStyle = selectedDie && !hoverInfo ? "#f59e0b" : "#6366f1";
      ctx.lineWidth = Math.max(1.5, Math.min(2.5, zoom * 1.5));
      ctx.strokeRect(
        activeDie.x * cellW + 0.5,
        activeDie.y * cellH + 0.5,
        Math.max(2, cellW - 1),
        Math.max(2, cellH - 1)
      );
    }
  }, [dims.valid, dims.rows, dims.cols, zoom, canvasSize, activeDie, selectedDie, hoverInfo]);

  const resolveEventDie = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !dims.valid) return null;
    const rect = canvas.getBoundingClientRect();
    const coord = pointToDieCoord(
      e.clientX - rect.left,
      e.clientY - rect.top,
      rect.width,
      rect.height,
      dims.rows,
      dims.cols
    );
    if (!coord) return null;
    return {
      x: coord.x,
      y: coord.y,
      status: readDieStatus(waferMap, coord.y, coord.x),
    };
  };

  const handleMouseMove = (e) => {
    const next = resolveEventDie(e);
    setHoverInfo((prev) => (isSameDie(prev, next) ? prev : next));
  };

  const handleClick = (e) => {
    const hit = resolveEventDie(e);
    if (!hit) return;
    canvasRef.current?.focus({ preventScroll: true });
    setSelectedDie((prev) =>
      prev && prev.x === hit.x && prev.y === hit.y ? null : hit
    );
  };

  const handleKeyDown = (e) => {
    if (!dims.valid) return;
    if (e.key === "Escape") {
      if (selectedDie || hoverInfo) {
        e.preventDefault();
        e.stopPropagation();
        setSelectedDie(null);
        setHoverInfo(null);
      }
      return;
    }
    const nextCoord = moveDieCursor(selectedDie || hoverInfo, e.key, dims.rows, dims.cols);
    if (!nextCoord) return;
    e.preventDefault();
    const nextDie = {
      x: nextCoord.x,
      y: nextCoord.y,
      status: readDieStatus(waferMap, nextCoord.y, nextCoord.x),
    };
    setHoverInfo(null);
    setSelectedDie(nextDie);
  };

  return (
    <div className="bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {title || "晶圆缺陷热力图 (Wafer Map)"}
          </h3>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <p id="wafer-map-die-status" aria-live="polite" role="status">
              {hoverInfo
                ? `Die (${hoverInfo.x}, ${hoverInfo.y}) · ${STATUS_LABEL[hoverInfo.status] ?? STATUS_LABEL[0]}`
                : selectedDie
                ? `已锁定 Die (${selectedDie.x}, ${selectedDie.y}) · ${STATUS_LABEL[selectedDie.status] ?? STATUS_LABEL[0]}`
                : "悬停、点击或聚焦后用方向键查看单颗 Die 坐标与良/废状态"}
            </p>
            {selectedDie && (
              <button
                type="button"
                onClick={() => setSelectedDie(null)}
                className="text-[11px] text-indigo-600 dark:text-indigo-400 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded"
              >
                取消锁定
              </button>
            )}
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={zoom <= 0.75}
            onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            title="缩小"
            aria-label="缩小晶圆图"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={zoom === 1}
            onClick={() => setZoom(1)}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            title="重置缩放"
            aria-label="重置晶圆图缩放"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={zoom >= 2}
            onClick={() => setZoom((z) => Math.min(2, +(z + 0.25).toFixed(2)))}
            className="p-1.5 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            title="放大"
            aria-label="放大晶圆图"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="flex overflow-auto max-h-[340px] bg-slate-100 dark:bg-slate-950 rounded-lg p-2 border border-slate-200 dark:border-slate-800/80">
        {dims.valid ? (
          <div
            className="relative m-auto shrink-0"
            style={{ width: `${canvasSize}px`, height: `${canvasSize}px` }}
          >
            <canvas
              ref={canvasRef}
              tabIndex={0}
              role="application"
              aria-roledescription="晶圆热力图坐标检查器"
              aria-describedby="wafer-map-die-status"
              aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight Home End Escape"
              aria-label={`晶圆缺陷热力图 (${dims.cols}×${dims.rows})，点击或使用方向键检查单颗 Die 坐标，按 Esc 取消锁定`}
              onMouseMove={handleMouseMove}
              onMouseLeave={() => setHoverInfo(null)}
              onClick={handleClick}
              onKeyDown={handleKeyDown}
              className="block cursor-crosshair rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            />
            <canvas
              ref={overlayCanvasRef}
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 rounded"
            />
          </div>
        ) : (
          <div className="h-64 m-auto flex items-center justify-center text-xs text-slate-600 dark:text-slate-400">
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
