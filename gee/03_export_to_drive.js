// ============================================================
// DakhlaWatch AI — GEE Script 03
// Export NDWI GeoTIFFs to Google Drive
// After running: open Tasks tab → Run All
// ============================================================

var years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];

// Export NDWI composite per year
years.forEach(function(y) {
  var img = yearlyNDWI
    .filter(ee.Filter.eq('year', y))
    .first()
    .toFloat();

  Export.image.toDrive({
    image:          img,
    description:    'dakhla_ndwi_' + y,
    folder:         'DakhlaWatch',
    fileNamePrefix: 'ndwi_' + y,
    region:         dakhla_aoi,
    scale:          10,
    crs:            'EPSG:32628',
    maxPixels:      1e9,
    fileFormat:     'GeoTIFF'
  });
});

// Export 5-band Sentinel-2 composite per year (model input features)
years.forEach(function(y) {
  var composite = s2_collection
    .filterDate(ee.String(y).cat('-01-01'),
                ee.String(y).cat('-12-31'))
    .median()
    .divide(10000)
    .toFloat();

  Export.image.toDrive({
    image:          composite,
    description:    'dakhla_s2_' + y,
    folder:         'DakhlaWatch',
    fileNamePrefix: 's2_composite_' + y,
    region:         dakhla_aoi,
    scale:          10,
    crs:            'EPSG:32628',
    maxPixels:      1e9,
    fileFormat:     'GeoTIFF'
  });
});

print('Export tasks created. Open Tasks tab and click Run All.');
print('Files will appear in Google Drive > DakhlaWatch/ folder.');
