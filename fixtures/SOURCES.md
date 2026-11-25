# BB72 circuit inputs

The two 6-round Z-memory Stim circuits are copied byte for byte from AKTKN/decoder-confidence, commit `92e71aecb8fad3cea5c6d909876a95069e99201f`, directory `circuits/bivariate_bicycle_code_Z`. The source filenames include `d=6,rounds=6,noisemodel=uniform,p=0.003` and `ibm_reproduce=True`.

| Local file | Source switch | Upstream Git blob |
|---|---|---|
| bb72_z6_basis_p0003.stim | use_both=False | 7bd1a4f50a4c28f7b4eeff96c616a137cb44ecd1 |
| bb72_z6_p0003.stim | use_both=True | 8ce105b6afc85faa50f6440b508e089c996d18f9 |

Source: [decoder-confidence](https://github.com/AKTKN/decoder-confidence/tree/92e71aecb8fad3cea5c6d909876a95069e99201f/circuits/bivariate_bicycle_code_Z).

The unmodified BB72 X-memory template (`bb72_x6_tempo_p0004.stim`) is the public Relay-BP benchmark circuit distributed with the TEMPO-BP authors' code at commit `2fe0b2e841322b5ede3ec50ba84cf9e41cac4aa1`. The authors credit the benchmark to public Relay-BP reference code. Their codebase is Apache-2.0. Third-party materials retain their original terms. The probability in the filename is the original uniform gate noise. The Python loader substitutes the configured single probability on the recognized noise instructions without changing the schedule.

[Upstream repository and third-party notices](https://github.com/Yomure/tempo-bp/blob/2fe0b2e841322b5ede3ec50ba84cf9e41cac4aa1/THIRD_PARTY_NOTICES.md).
