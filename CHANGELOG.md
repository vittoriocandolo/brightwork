# Changelog

All notable changes to Brightwork are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Within a version, a patch renders the same samples bit for
bit on one platform with the same NumPy and SciPy, and the same sound on any other, the same samples to within a
millionth of full scale; a change to the sound of an existing patch is a new version.

## [0.1.0] - Unreleased

The first public release. The presets' voicing may change in later versions, and each such change will be recorded here.

### Added

- A one-voice hi-hat, cymbal and percussion synthesizer: noise sources of seeded modes or continuous noise in a band,
  tones of square or sine partials struck at zero phase or free, damping that makes frequencies above a chosen one decay
  faster, a spread that gives each mode a decay of its own, bloom that makes high ones rise later, chatter that gates a
  source as plates that slap, a damper over every source, and a tanh drive, all computed at 32 times the sample rate. A
  render depends only on its patch: the cymbal is its seed, the strike its take.
- The validated domain: every render reports whether it lies where its aliasing is demonstrated below −100 dB, from a
  rule refit on an adversarial grid of 1,585 fixtures, with the cause of any predicted aliasing and the drive headroom
  left before the status changes. `brightwork verify` checks a render against a reference rendered at 128 times the base
  rate, itself checked against one at 256.
- Rattles for shakers, tambourines, maracas and cabasas: any source can sound at a seeded stream of collisions,
  `grains_hz` of them a second at the shape's peak, one to a cell of time, thinning out with the shape, each ringing for
  `grain_ms`, as loud at the peak as the plain source. Sources with the same rate share their collisions. Every
  collision is smooth and counted by the validated-domain rule.
- Frozen minimum-phase decimators and linear-phase interpolators for the 44.1 and 48 kHz families, verified by checksum.
- Storage: a low-resolution sample memory, opt-in. The sources are stored at a rate the internal rate divides, rounded
  to a few bits against their peak without dither, and played back through a held DAC and a Gaussian low-pass, delayed
  so that it never answers before its input; the damper is its decay. The playback is smooth and exact, so storage
  leaves the validated domain to the damper and the drive.
- Twenty-eight presets to start from, matched in loudness and sharing one output setting: the hats `closed`, `open`,
  `pedal`, `half-open`, `analog`, `analog-open`, `machine-closed` and `machine-open`; the cymbals `crash`, `ride`,
  `bell`, `analog-cymbal`, `sizzle`, `china` and `splash`; the tops `shaker` and `tambourine`; and `house-open`,
  `house-ride`, `house-tamb`, `tight`, `top`, `shaker-16`, `offbeat`, `trance-ride`, `trance-crash`, `dead` and `wash`.
- Patches in TOML, read as UTF-8 or UTF-16, with every field required, every problem reported with its field path, and a
  canonical form. Schema 3 is current; patches of schemas 1 and 2 still read and render exactly as they always sounded.
- Editing commands that write a complete patch, to standard output or with `-o` to a file: `pitch` by semitones or to a
  note, `stretch` of chosen curves, `choke` with a 60 dB release, and `softer`, the same cymbal struck softer.
- Exports at 44.1, 48, 88.2, 96, 176.4 and 192 kHz, as float32 or as 24- or 16-bit PCM with seeded TPDF dither, at a
  gain, a sample peak or a true peak, measured exactly between the samples, with the root key in a `smpl` chunk and the
  patch and its provenance in a `cymb` chunk, which `brightwork extract` gives back. Overs are reported, never clipped.
- Round-robin sets of takes sharing one gain, with optional level matching, and stereo files of consecutive takes.
- `brightwork audition`: live playback that re-renders on every save, on a tempo grid with patterns, chokes and a bed,
  or alternating with a sample matched in loudness, in a blind order revealed at the end. It opens the device at the
  patch's rate or says it cannot: through WASAPI on Windows, with Core Audio told to switch the rate on macOS. Dropouts
  are counted and reported.
- `brightwork pack`: kits of keys with velocity layers on a square law, takes as round robins and choke groups, mapped
  by an SFZ file and checked in sfizz and liquidsfz, and written only if every file passes its gates: a true peak at or
  below 0 dBTP, no sample over the format's ceiling, and first and last samples below −90 dBFS.
- Exit statuses a script can rely on: 0 when done, 1 for a refusal or a failure, 2 for bad input, 130 after Ctrl+C; a
  reader that goes away, as `| head` does, ends a command quietly.
- Input that cannot be misread: a kit whose names a sampler would read as part of its SFZ map is refused;
  `brightwork extract` never prints control characters, which a terminal would act on; WAVs, embedded chunks and patches
  are read with every size checked, so a damaged or crafted file is refused with its reason; beds and samples holding
  values that are not numbers are refused before they reach the device. Releases are published with attestations of
  where they were built.
