
# CARA — Final Benchmark Report

## Dataset
- Total queries: 100
- Exact historical overlaps: 0
- Held-out queries: 100
- Queries with at least one sufficient response: 50

## Routing Performance
- Routing agreement: 69.00%
- Solvable-query routing agreement: 44.00%
- Answer sufficiency: 45.00%
- Small model usage: 13.00%
- Medium model usage: 87.00%
- Average routing overhead: 27.28 ms

## Robustness
- Paraphrase pairs tested: 10
- Paraphrase routing consistency: 80.00%

## Baseline Comparison

                   Method  Routing Agreement (%)  Answer Sufficiency (%)  Small Usage (%)  Medium Usage (%)
             Always Small                   34.0                    34.0            100.0               0.0
            Always Medium                   66.0                    47.0              0.0             100.0
Random Routing (Expected)                   50.0                    40.5             50.0              50.0
                     CARA                   69.0                    45.0             13.0              87.0
     Oracle (Theoretical)                  100.0                    50.0             34.0              66.0

## Latency Comparison

          Method  Average Latency (s)  Median Latency (s)  P95 Latency (s)  Total Time (s)
    Always Small               22.235              28.737           33.124        2223.494
   Always Medium                6.938               8.242           10.026         693.839
CARA (Estimated)                8.433               8.359           20.295         843.347

## Shift Awareness

      group  confidence  local_reliability  evidence_strength  familiarity  shift_penalty  medium_usage_percent
   Original      0.5019             0.8307             0.3192       0.3221         0.2406                  60.0
 Paraphrase      0.4978             0.7923             0.3293       0.3351         0.2178                  60.0
Shift Probe      0.5938             0.8322             0.4043       0.4091         0.0999                  60.0

## Limitations

1. Response sufficiency labels are preliminary AI-reviewed labels.
2. Several model responses were truncated.
3. Zero exact historical overlap does not rule out semantic overlap.
4. CARA latency is estimated using recorded inference times.
5. The shift probes are exploratory, not verified out-of-distribution samples.
6. Shift detection requires further calibration and validation.
7. CARA did not outperform Always Medium in answer sufficiency
   or estimated latency on this benchmark.

## Conclusion

CARA demonstrates functional adaptive multi-model routing,
with measurable routing agreement, low routing overhead,
and paraphrase consistency. Further calibration and evaluation
are necessary to establish performance and efficiency advantages.
