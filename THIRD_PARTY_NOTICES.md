# Third-Party Notices

This project bundles a few browser-side libraries in `static/vendor/` so the
local UI can run without a package build step.

## Leaflet

- Files: `static/vendor/leaflet.js`, `static/vendor/leaflet.css`
- Upstream: https://leafletjs.com/
- Version in bundled header: 1.9.4
- Copyright: 2010-2023 Vladimir Agafonkin, 2010-2011 CloudMade
- License: BSD 2-Clause

## Three.js

- Files: `static/vendor/three.module.js`, `static/vendor/OrbitControls.js`,
  `static/vendor/PLYLoader.js`
- Upstream: https://threejs.org/
- Version in bundled header: r169
- Copyright: Three.js authors
- License: MIT

If these vendor files are updated, recheck the upstream license headers before
publishing a release.
