# skeptic.source-check.r1 notebook (round 1, stage r1verify)

24 unverified facts/sources/dead ends were listed. Checked 6, chosen by citation count and by what the group A table rests on.

| target | kind | verdict | verdict id | how |
|---|---|---|---|---|
| M000010 | source (Babu et al. 2020) | verified | M000031 | PDF fetched, pdftotext, every figure searched (dl/babu.txt) |
| M000011 | source (AQR 2018) | verified | M000032 | PDF fetched (dl/aqr2018.txt). "net of manager fees" is not in this PDF |
| M000012 | source (Meketa 2025) | verified | M000033 | PDF fetched (dl/meketa.txt). "total return" is not in this PDF |
| M000005 | source (Hurst et al. 2017) | verified | M000034 | PDF fetched; exhibits are images, rendered with pymupdf (dl/hurst_p*.png) and read |
| M000019 | source (AQR TSMOM xlsx) | verified | M000035 | xlsx fetched; SHA-256 equals seat A.1's copy; 497 rows Jan 1985-May 2026 |
| M000027 | fact (live basket + 60/40) | verified | M000036 | combine.py re-run on a copy: output byte-identical; 2 Yahoo inputs re-fetched and equal; bootstrap seed and block varied (repro/) |

Not checked (18): M000004, 6, 7, 8, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 26, 28, 29, 30.
M000026, M000028, M000029 share results.txt with M000027, and that file reproduced byte for byte, but their figures were not compared with it line by line.

Tools that worked here: curl with a browser user agent for all five URLs; pdftotext -layout; `uv run --no-project --python 3.12 --with pymupdf` to render PDF pages to PNG (Read tool shows PNGs).
