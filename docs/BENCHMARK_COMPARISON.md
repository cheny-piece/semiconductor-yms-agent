# semiconductor-yms-agent — Quantified Before/After Benchmark Report

- **Generated At**: `2027-01-02T10:05:59.535099+00:00`
- **Baseline Source**: `metrics_jsonl:eval_compare`
- **Focus Areas**: `semiconductor-industrial-ai, or-timeseries-causal, frontier-models-gemini-claude-gpt-deepseek, agent-harness`

<!-- BENCHMARK_SYNC:START -->
<!-- BENCHMARK_META: {"service":"semiconductor-yms-agent","generated_at":"2027-01-02T10:05:59.535099+00:00","test_count":237,"cache_hit_rate":1.0,"memory_rss_mb":128.92,"eval_metrics":{"commonality_top1_hit_rate":1.0,"commonality_top3_hit_rate":1.0,"commonality_fpr":0.0,"vision_report_present":true,"ecs_rss_mb":154.8}} -->
### 最新实测量化对照（`eval-compare` 自动同步）
- **同步时间**：`2027-01-02T10:05:59.535099+00:00` | **回归测试**：**`237 passed`**

| 维度 | Before（基线/冷态） | After（当前/缓存态） | 变化量 |
|---|---:|---:|---:|
| 缓存命中率 | 100.0% | 100.0% | +0.0 pp |
| P50 延迟 | 22.31 ms | 24.40 ms | +2.09 ms |
| P95 延迟 | 29.64 ms | 33.49 ms | +3.85 ms |
| 进程 RSS | 128.38 MB | 128.92 MB | +0.54 MB |

**真实场景评测指标**：
- `commonality_top1_hit_rate`: `1.0`
- `ecs_rss_mb`: `154.8`
<!-- BENCHMARK_SYNC:END -->

## Raw Before/After JSON
```json
{
  "before": {
    "cache_hit_rate": 1.0,
    "latency_p50_ms": 22.31,
    "latency_p95_ms": 29.64,
    "memory_rss_mb": 128.38,
    "eval_metrics": {
      "commonality_top1_hit_rate": 1.0,
      "commonality_top3_hit_rate": 1.0,
      "commonality_fpr": 0.0,
      "vision_report_present": true,
      "ecs_rss_mb": 154.8
    }
  },
  "after": {
    "cache_hit_rate": 1.0,
    "latency_p50_ms": 24.4,
    "latency_p95_ms": 33.49,
    "memory_rss_mb": 128.92,
    "eval_metrics": {
      "commonality_top1_hit_rate": 1.0,
      "commonality_top3_hit_rate": 1.0,
      "commonality_fpr": 0.0,
      "vision_report_present": true,
      "ecs_rss_mb": 154.8
    }
  },
  "delta": {
    "cache_hit_rate_pp": 0.0,
    "latency_p50_ms": 2.09,
    "latency_p95_ms": 3.85,
    "memory_rss_mb": 0.54
  },
  "ab_details": null
}
```
