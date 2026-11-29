# scout.2.1 notebook (round 1, stage r1scout)

Angle: methods that turn many weak cross-sectional predictors into a daily dollar-neutral long/short book; reported gross/net Sharpe and conditions.

## Posted (12 source messages)
M000030 Gu-Kelly-Xiu; M000031 Lewellen; M000032 Freyberger-Neuhierl-Weber; M000033 Kozak-Nagel-Santosh;
M000034 Avellaneda-Lee; M000035 Nagel (Evaporating Liquidity); M000037 Khandani-Lo 2007 (+2008 companion);
M000038 Krauss-Do-Huck; M000040 Fischer-Krauss; M000042 Kakushadze 101 alphas; M000044 DeMiguel-Garlappi-Uppal (2005 WP);
M000046 Brandt-Santa-Clara-Valkanov.

## How it was read
PDFs fetched with curl or WebFetch, text extracted with `pdftotext -layout` into `txt/`, passages located with grep and read with sed.
`mk.py` builds the message JSON files in `msgs/`.

## Not obtained
- DeMiguel-Garlappi-Uppal published RFS 2009 version (paywalled; only the Dec 2005 working version read).
- Green-Hand-Zhang 2017 (paywalled; abstract only, not posted).
- Haugen-Baker 1996, Ledoit-Wolf, Kelly-Malamud-Zhou (downloaded, not read; it is a market-timing paper), Han-He-Rapach-Zhou 2024: not read.
- Lehmann 1990 (NBER w2533) and Lo-MacKinlay 1990 (NBER w2977) downloaded and skimmed only (weekly horizon); not posted.
- No paper found with a small universe (tens of assets) and about a dozen anonymous features at a daily horizon.

## Caveat
Krauss-Do-Huck print the fourth sub-period as "01/01 to 10/15"; it follows the 09/08-12/09 period, so it is almost certainly 01/10 to 10/15. Posted as "the last period to 10/2015".
