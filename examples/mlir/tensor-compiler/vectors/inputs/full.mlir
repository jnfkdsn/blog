// A whole tile with no mask. The accumulator still matters.
func.func @full(%a: vector<2x4xi32>, %b: vector<4x3xi32>,
                %acc: vector<2x3xi32>) -> vector<2x3xi32> {
  %r = vector.contract {
    indexing_maps = [affine_map<(u,v,t)->(u,t)>,
                     affine_map<(u,v,t)->(t,v)>,
                     affine_map<(u,v,t)->(u,v)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>
  } %a, %b, %acc : vector<2x4xi32>, vector<4x3xi32> into vector<2x3xi32>
  return %r : vector<2x3xi32>
}
