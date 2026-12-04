# Third-party data in this folder

## Gaia DR4 coefficients for photometric error renormalisation

`AdditionalErrorsGfov.csv`, `AdditionalErrorsBp.csv` and `AdditionalErrorsRp.csv` are
unmodified copies of three of the four tables in ESA's archive
`gaia-dr4-coefficients-for-photometric-error-renormalization.zip`, and `ESA-README.txt`
is the archive's own readme. The per-CCD G table (`AdditionalErrorsGccd.csv`) belongs to
the CCD-level product, which cuPeriod does not read, and is not included.

- Source: <https://www.cosmos.esa.int/web/gaia/dr4-coefficients-for-photometric-error-renormalization>
  (archive at `anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/`), retrieved
  2026-12-04.
- Data set: Gaia DR4 coefficients for photometric error renormalisation.
- Licence: the Gaia data licence, <https://www.cosmos.esa.int/web/gaia-users/license>.
  These files are distributed under that licence, not under cuPeriod's GPL-3.0-or-later.
- Credits: ESA/Gaia/DPAC/CU5.
- Citation: "Gaia Data Release 4: Photometric calibrations and catalogue",
  D. W. Evans et al.
- Acknowledgement (as ESA asks): This product makes use of public data provided by
  ESA/Gaia/DPAC/CU5 and prepared by Saad Ahmed and Dafydd Wyn Evans.

SHA-256 of the copies, which match the files in ESA's archive:

```text
ab1ace3f92c9f65d21ef4b0be7441d3fd6da8c5d452b4f6a5aa718004ee86bf3  AdditionalErrorsGfov.csv
183f0ec132f6f8b8ec485e12602d3df44067b08239b1a9f73232e5ef7e691617  AdditionalErrorsBp.csv
32742745c74946e10ee024f07d50798f91e40cc872ae3617a6a3e8ea8ad61537  AdditionalErrorsRp.csv
```
