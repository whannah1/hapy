# Watermarking E3SM Images and Videos

**Status:** Voluntary guidance. A formal E3SM policy on watermarking is still to be determined.

If you are producing E3SM images, animations, or videos for PR or publicity, please consider adding the E3SM logo watermark with `add_e3sm_watermark.py`. It helps credit the project consistently when visuals circulate beyond E3SM, and it supports the policy on the [Acknowledge E3SM](https://e3sm.org/policies/acknowledge-e3sm/) page.

## When to consider it

Visuals of E3SM model output, data, or tools intended for an external audience, such as press, news, social media, websites, outreach materials, talks, and posters.

## Suggestions

1. **Use the official logo** from [E3SM Templates and Logos](https://e3sm.org/resources/e3sm-templates-and-logos/). `E3SM_Logo.jpg` has also been provided in this directory.
2. **Keep it visible but unobtrusive.** Use `--frame` so the logo sits inside the plot area and does not cover data, labels, or color bars.
3. **Keep the original.** The script never overwrites its input; retain the unwatermarked source.
4. **Check the result.** Use `--preview preview.png` before encoding long videos, then review the final output.
5. **Add the written acknowledgment** where the format allows (captions, slides, press releases). The watermark does not replace it:

   > This research was supported as part of the Energy Exascale Earth System Model (E3SM) project, funded by the U.S. Department of Energy, Office of Science, Office of Biological and Environmental Research Earth Systems Model Development Program area of Earth and Environmental System Modeling.

   If computing resources at ALCF, ANL, NERSC, OLCF, or PNNL were used, also include the matching facility acknowledgment from the policy page.

## Usage

```bash
python add_e3sm_watermark.py INPUT LOGO OUTPUT [options]
```

Defaults (bottom-left, 14% of frame width, 85% opacity) suit most content.

| Goal | Option |
| --- | --- |
| Choose a corner or edge | `--position top-right` |
| Keep logo inside a plot or map | `--frame LEFT TOP RIGHT BOTTOM` |
| White logo for dark backgrounds | `--whiten 1` |
| Set logo size | `--width 280` |
| Preview first frame only | `--preview preview.png` |
| Reuse settings across a team | `--config watermark.toml` |

A transparent PNG logo gives cleaner edges than a JPEG. Run `--help` for the full manual.
