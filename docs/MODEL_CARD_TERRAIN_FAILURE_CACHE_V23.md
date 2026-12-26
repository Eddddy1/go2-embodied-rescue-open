# v23 corrective actor model card

- Uniform checkpoint SHA256 `8fd9c5c3ba30a01f04926c8663573f25e40d0e9f7554bad47d35ea8377882ba0`;
  Thompson checkpoint SHA256 `95b63aa70290b537c172aefd3c9d43ba36b28ca9017b148418caa864c00b6347`.
  Both numeric NPZ, 256→128→128→12 direct actor; loader
  `training_public.terrain_direct_distill_v20.load_actor`.
- On-policy learner failure cache from genuine native normal-origin flat/
  original episodes. 80 actual corrective branch attempts per arm with
  train-only exact carried state restoration, 1600 gradient updates each.
  Uniform safe corrections488 labels, Thompson608; prior train-only
  2803 teacher labels replayed. External frozen teacher outputs queried
  only for train branches; external weights not included.
- Test all strict0/16 success; Thompson physical risk9/16 vs uniform16/16
  and initial16/16, timeout7; mean progress .375m vs .515/.524m.
  Both strict promotion gates fail; keep existing defaults.
- Ideal simulator sensing, limited curriculum, high failure and slow
  motion. Diagnostic simulation only, not hardware or safety evidence.
