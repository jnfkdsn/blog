; ModuleID = '<stdin>'
source_filename = "<stdin>"
target triple = "x86_64-pc-linux-gnu"

define i32 @sample(i32* %p, i64 %n, i32 %x, i32 %y) {
entry:
  %positive = icmp sgt i64 %n, 0
  br i1 %positive, label %pre, label %end

pre:                                              ; preds = %entry
  %bias = mul i32 %x, %y
  br label %loop

loop:                                             ; preds = %loop, %pre
  %i = phi i64 [ 0, %pre ], [ %j, %loop ]
  %a = phi i32 [ 0, %pre ], [ %b, %loop ]
  %offset = mul i64 %i, 3
  %addr = getelementptr i32, i32* %p, i64 %offset
  %value = load i32, i32* %addr, align 4
  %term = add i32 %value, %bias
  %b = add i32 %a, %term
  %j = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %j, %n
  br i1 %more, label %loop, label %exit

exit:                                             ; preds = %loop
  %sum = phi i32 [ %b, %loop ]
  br label %end

end:                                              ; preds = %exit, %entry
  %r = phi i32 [ 0, %entry ], [ %sum, %exit ]
  ret i32 %r
}
