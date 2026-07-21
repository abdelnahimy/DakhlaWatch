// ============================================================
// DakhlaWatch AI — GEE Script 01
// Load Sentinel-2 collection for Dakhla AOI
// Paste into: code.earthengine.google.com
// ============================================================

// 1. Define Dakhla bounding box (peninsula + Atlantic Port)
var dakhla_aoi = ee.Geometry.Rectangle([
  -16.10, 23.50,   // [west, south]
  -15.60, 24.20    // [east, north]
]);

// 2. Load Sentinel-2 Surface Reflectance archive
var s2_collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(dakhla_aoi)
  .filterDate('2017-01-01', '2026-01-01')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  .select(['B2', 'B3', 'B4', 'B8', 'B11']);

// 3. Check scene count per year
var years = ee.List.sequence(2017, 2025);
years.evaluate(function(yList) {
  yList.forEach(function(y) {
    var count = s2_collection
      .filterDate(y + '-01-01', y + '-12-31')
      .size();
    count.evaluate(function(n) {
      print('Year ' + y + ': ' + n + ' clean scenes');
    });
  });
});

// 4. Preview first scene on map
Map.centerObject(dakhla_aoi, 11);
Map.addLayer(
  s2_collection.first(),
  {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000},
  'First Sentinel-2 scene'
);
Map.addLayer(dakhla_aoi, {color: '#1E90C8'}, 'Dakhla AOI', false, 0.4);
