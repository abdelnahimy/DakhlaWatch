// ============================================================
// DakhlaWatch AI — GEE Script 02
// Compute NDWI and extract yearly shorelines
// Run AFTER Script 01 in the same editor session
// ============================================================

// NDWI = (Green - NIR) / (Green + NIR)
function addNDWI(image) {
  var ndwi = image.normalizedDifference(['B3', 'B8']).rename('NDWI');
  return image.addBands(ndwi);
}

var s2_ndwi = s2_collection.map(addNDWI);

// Build yearly median composites (auto cloud removal)
var years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];

var yearlyNDWI = ee.ImageCollection(
  years.map(function(y) {
    return s2_ndwi
      .filterDate(ee.String(y).cat('-01-01'),
                  ee.String(y).cat('-12-31'))
      .select('NDWI')
      .median()
      .set('year', y);
  })
);

// Visualize NDWI palette
var ndwi_palette = {
  palette: ['#C49A2E', '#ffffff', '#1E90C8'],
  min: -0.5, max: 0.5
};

Map.addLayer(
  yearlyNDWI.filter(ee.Filter.eq('year', 2017)).first(),
  ndwi_palette, 'NDWI 2017'
);
Map.addLayer(
  yearlyNDWI.filter(ee.Filter.eq('year', 2025)).first(),
  ndwi_palette, 'NDWI 2025'
);

print('Yearly NDWI collection ready. Proceed to Script 03 to export.');
