func.func private @route(%c: i1, %p: tuple<i32, i32>, %tag: i32)
    -> (tuple<i32, i32>, i32) {
  cf.cond_br %c, ^left, ^right
^left:
  cf.br ^out(%p, %tag : tuple<i32, i32>, i32)
^right:
  %a = arith.constant 7 : i32
  %b = arith.constant 3 : i32
  %alt = my.pack %a, %b : tuple<i32, i32>
  cf.br ^out(%alt, %tag : tuple<i32, i32>, i32)
^out(%q: tuple<i32, i32>, %t: i32):
  return %q, %t : tuple<i32, i32>, i32
}

func.func @probe(%c: i1, %x: i32) -> i32 {
  %y = arith.constant 22 : i32
  %tag = arith.constant 5 : i32
  %p = my.pack %x, %y : tuple<i32, i32>
  %q, %t = func.call @route(%c, %p, %tag) : (i1, tuple<i32, i32>, i32) -> (tuple<i32, i32>, i32)
  %a = my.first %q : tuple<i32, i32>
  %b = my.second %q : tuple<i32, i32>
  %diff = arith.subi %a, %b : i32
  %sum = arith.addi %a, %b : i32
  %trace = func.call @outside(%sum) : (i32) -> i32
  %trace2 = func.call @outside(%t) : (i32) -> i32
  return %diff : i32
}
func.func private @outside(i32) -> i32
