# Changelog

## 0.2.0 (release candidate for first public distribution)

### Added

- Caliph packages the modular PyTorch framework for encoder, decoder and
  encoder–decoder models, component registration, training, generation and export.

### Changed

- The distribution and Python import are now `caliphflow`. See the
  [checkpoint migration guide](docs/serialization/migration.md).

### Fixed

- Standalone encoders and decoders snapshot nested configuration containers
  and isolate their recorded settings from custom component factories.
- The Multi30K notebook imports its display and generation helpers explicitly.
