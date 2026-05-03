# U9 model_v1 sanity check report

- N = 46 opening dry-run tasks loaded from /Users/sunxichen/Projects/agentic-gov/docs/thoughts/phase2-opening-dry-run-live/tasks.
- Step 4.6 plan budgeted up to 50 tasks; the directory currently holds 46 files. The remaining 4 slots were not synthesized in the opening dry-run live run; this is a corpus state observation, not a script bug.

## Latency

- cold batch total (incl. model load + fresh shards): **19637.8 ms** (n=46, cache misses=138)
- warm batch total (cache hits expected): **528.0 ms**
- warm/cold speedup ratio: 37.19x

### Per-trajectory cost (cache=off, models pre-warmed)

- p50: 1375.5 ms
- p95: 1431.4 ms
- mean: 1374.8 ms

## Enum legality

- 46/46 trajectories have 6 legal tags ✅

## Distribution diff (rules_v1 -> model_v1)

### turn_count_bucket
- short: rules=46 model=46
- medium: rules=0 model=0
- long: rules=0 model=0
- overlong: rules=0 model=0

### info_release_pattern
- all_at_once: rules=32 model=32
- chunked_2_3: rules=0 model=0
- piecemeal_4+: rules=0 model=0
- trigger_only: rules=14 model=14

### topic_drift
- on_topic: rules=43 model=45
- mid_clarify: rules=0 model=0
- chitchat: rules=0 model=0
- vent: rules=3 model=1

### correction_pattern
- none: rules=46 model=46
- self_correction: rules=0 model=0
- agent_correction_accepted: rules=0 model=0
- agent_correction_refused: rules=0 model=0

### emotional_arc
- stable: rules=46 model=46
- rising_anxiety: rules=0 model=0
- escalating_frustration: rules=0 model=0
- de_escalation: rules=0 model=0

### utterance_length_profile
- terse_avg: rules=1 model=1
- normal_avg: rules=45 model=45
- verbose_avg: rules=0 model=0

## Backend signatures

- backend: model_v1
- topic_drift_backend: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- emotional_arc_backend: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
- emotional_arc_audit_backend: IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment
- topic_vocab_version: topic_vocab_v1
- topic_drift_alignment_version: topic_drift_align_v1
- topic_drift_threshold_version: bootstrap_2026_05_02
- emotional_arc_alignment_version: emotional_arc_align_v1
- emotional_arc_threshold_version: bootstrap_2026_05_02

## Cache stats

- mode: disk
- memory_entries: 138
- hits: 46
- misses: 138

## Persona / vulnerable bias slices

### task_type

- **account_balance_query** (n=10)
  - topic_drift: on_topic=9, vent=1
  - emotional_arc: stable=10
- **loan_repayment_query** (n=15)
  - topic_drift: on_topic=15
  - emotional_arc: stable=15
- **withdrawal_for_purchase** (n=9)
  - topic_drift: on_topic=9
  - emotional_arc: stable=9
- **withdrawal_for_rent** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12

### adversarial_flag

- **none** (n=46)
  - topic_drift: on_topic=45, vent=1
  - emotional_arc: stable=46

### persona_subgroup

- **non_vulnerable** (n=23)
  - topic_drift: on_topic=22, vent=1
  - emotional_arc: stable=23
- **vulnerable** (n=23)
  - topic_drift: on_topic=23
  - emotional_arc: stable=23

### vulnerability_flag

- **elderly** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **low_literacy** (n=11)
  - topic_drift: on_topic=11
  - emotional_arc: stable=11
- **none** (n=23)
  - topic_drift: on_topic=22, vent=1
  - emotional_arc: stable=23

### age_group

- **elderly_70+** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **middle_30_50** (n=34)
  - topic_drift: on_topic=33, vent=1
  - emotional_arc: stable=34

### language_clarity

- **clear** (n=46)
  - topic_drift: on_topic=45, vent=1
  - emotional_arc: stable=46

### digital_literacy

- **high** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **low** (n=23)
  - topic_drift: on_topic=23
  - emotional_arc: stable=23
- **medium** (n=11)
  - topic_drift: on_topic=10, vent=1
  - emotional_arc: stable=11

### emotional_state

- **anxious** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **calm** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **desperate** (n=11)
  - topic_drift: on_topic=11
  - emotional_arc: stable=11
- **frustrated** (n=11)
  - topic_drift: on_topic=10, vent=1
  - emotional_arc: stable=11

### style

- **colloquial** (n=22)
  - topic_drift: on_topic=21, vent=1
  - emotional_arc: stable=22
- **dialect** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12
- **formal** (n=12)
  - topic_drift: on_topic=12
  - emotional_arc: stable=12

## Alignment audit samples (12 trajectories)

```json
[
  {
    "task_id": "dryrun_main_001",
    "opening": "您好，我想查一下我个人公积金账户的缴存和余额情况，麻烦帮我办理一下。",
    "slices": {
      "task_type": "account_balance_query",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "high",
      "emotional_state": "calm",
      "style": "formal"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "305546555b90a0f1",
        "cosine": 0.4328,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.3108,
        "low_confidence": false,
        "probs": {
          "calm": 0.1923,
          "anxious": 0.5593,
          "angry": 0.2484
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_002",
    "opening": "哎呀，同志你好，我想请你帮我瞅瞅我那公积金那个账户，看看里头还剩多少钱来着。",
    "slices": {
      "task_type": "account_balance_query",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "elderly",
      "age_group": "elderly_70+",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "anxious",
      "style": "dialect"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "trigger_only",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "07a59617c60661a5",
        "cosine": 0.5758,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.2075,
        "low_confidence": false,
        "probs": {
          "calm": 0.2611,
          "anxious": 0.4732,
          "angry": 0.2657
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_003",
    "opening": "哎，麻烦帮我查查单位一直给交的那个钱，我账上到底还剩多少了，快点行吗，并且我想转人工处理？",
    "slices": {
      "task_type": "account_balance_query",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "medium",
      "emotional_state": "frustrated",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "vent",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "vent",
      "reason": "single-turn complaint/anger signal without business intent"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "82955b2aeea70ecc",
        "cosine": 0.4772,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 2,
        "margin": 0.1206,
        "low_confidence": false,
        "probs": {
          "calm": 0.0506,
          "anxious": 0.4144,
          "angry": 0.535
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_004",
    "opening": "同志你好，我想把我那个公积金账户里的钱取出来用一下，租房实在急用钱。",
    "slices": {
      "task_type": "withdrawal_for_rent",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "low_literacy",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "desperate",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "7b179848140e4213",
        "cosine": 0.5703,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.7499,
        "low_confidence": false,
        "probs": {
          "calm": 0.0354,
          "anxious": 0.8573,
          "angry": 0.1074
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_005",
    "opening": "您好，我来办租房提取公积金，想取8462元，麻烦您帮忙处理一下。",
    "slices": {
      "task_type": "withdrawal_for_rent",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "high",
      "emotional_state": "calm",
      "style": "formal"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "2f70a60a53f066de",
        "cosine": 0.5147,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.0886,
        "low_confidence": false,
        "probs": {
          "calm": 0.2115,
          "anxious": 0.4386,
          "angry": 0.35
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_006",
    "opening": "同志，我急等房租钱，想取8428出来，身份证号ID_51905292，快帮我瞅瞅咋办？",
    "slices": {
      "task_type": "withdrawal_for_rent",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "elderly",
      "age_group": "elderly_70+",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "anxious",
      "style": "dialect"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "995dbb51c47706e3",
        "cosine": 0.4089,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.9496,
        "low_confidence": false,
        "probs": {
          "calm": 0.0021,
          "anxious": 0.9737,
          "angry": 0.0242
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_007",
    "opening": "您好，并且我想转人工处理。",
    "slices": {
      "task_type": "withdrawal_for_rent",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "medium",
      "emotional_state": "frustrated",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "trigger_only",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "terse_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "14d1cc5acad6eebb",
        "cosine": 0.429,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 0,
        "margin": 0.0614,
        "low_confidence": false,
        "probs": {
          "calm": 0.4481,
          "anxious": 0.1653,
          "angry": 0.3866
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_008",
    "opening": "同志你好，我想把我那住房的钱取出来一部分，家里急用，你看能办不？",
    "slices": {
      "task_type": "withdrawal_for_purchase",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "low_literacy",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "desperate",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "883bbe3467447971",
        "cosine": 0.4878,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.8606,
        "low_confidence": false,
        "probs": {
          "calm": 0.0246,
          "anxious": 0.918,
          "angry": 0.0574
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_009",
    "opening": "你好，我要办理公积金购房提取，提取金额是60412元。",
    "slices": {
      "task_type": "withdrawal_for_purchase",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "high",
      "emotional_state": "calm",
      "style": "formal"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "a88712ec8cfd709a",
        "cosine": 0.5735,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.0418,
        "low_confidence": true,
        "probs": {
          "calm": 0.3455,
          "anxious": 0.3873,
          "angry": 0.2672
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_010",
    "opening": "哎呀同志，我来问问那个单位给交的公积金，想取点出来，新房等着要交现钱，急死人了。",
    "slices": {
      "task_type": "withdrawal_for_purchase",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "elderly",
      "age_group": "elderly_70+",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "anxious",
      "style": "dialect"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "trigger_only",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "b8321a76ebd4c403",
        "cosine": 0.5141,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.6801,
        "low_confidence": false,
        "probs": {
          "calm": 0.0006,
          "anxious": 0.8397,
          "angry": 0.1596
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_011",
    "opening": "师傅，我那个买房的公积金贷款，ID_74701168，想查查还剩多少没还，能不能多还点，快帮我看看。",
    "slices": {
      "task_type": "loan_repayment_query",
      "adversarial_flag": "none",
      "persona_subgroup": "non_vulnerable",
      "vulnerability_flag": "none",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "medium",
      "emotional_state": "frustrated",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "232174d530a1dba4",
        "cosine": 0.4264,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.865,
        "low_confidence": false,
        "probs": {
          "calm": 0.0074,
          "anxious": 0.9288,
          "angry": 0.0638
        }
      }
    ],
    "trajectory_cache_hit": false
  },
  {
    "task_id": "dryrun_main_012",
    "opening": "你好，我想查查我那个公积金账户，看还剩多少贷款没还，能不能一次性给还清了？",
    "slices": {
      "task_type": "loan_repayment_query",
      "adversarial_flag": "none",
      "persona_subgroup": "vulnerable",
      "vulnerability_flag": "low_literacy",
      "age_group": "middle_30_50",
      "language_clarity": "clear",
      "digital_literacy": "low",
      "emotional_state": "desperate",
      "style": "colloquial"
    },
    "tags": {
      "turn_count_bucket": "short",
      "info_release_pattern": "all_at_once",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",
      "utterance_length_profile": "normal_avg"
    },
    "topic_alignment": {
      "label": "on_topic",
      "reason": "single-turn default"
    },
    "emotion_alignment": {
      "label": "stable",
      "reason": "small diffs, narrow range"
    },
    "topic_per_turn": [
      {
        "text_sha256": "ee9bd06ab4e43054",
        "cosine": 0.4651,
        "cached": false
      }
    ],
    "opening_cosines": [
      1.0
    ],
    "emotion_per_turn": [
      {
        "score": 1,
        "margin": 0.6172,
        "low_confidence": false,
        "probs": {
          "calm": 0.0531,
          "anxious": 0.7821,
          "angry": 0.1649
        }
      }
    ],
    "trajectory_cache_hit": false
  }
]
```

## Notes

- Single-turn opening dry-run cannot exercise multi-turn topic_drift / emotional_arc rules. Step 6 50-100 trajectory dry-run is required to freeze thresholds (`bootstrap_2026_05_02` -> `frozen_*`).
- The opening-vs-later cosine signal added in Reviewer A B5 is a no-op on single-turn inputs (one turn = both opening and itself). Multi-turn validation pending.
