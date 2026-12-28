; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

; Function Attrs: memory(none)
declare double @erf(double) #0

define double @exp64(double %0) {
  %2 = call double @llvm.exp.f64(double %0)
  ret double %2
}

define double @erf64(double %0) {
  %2 = call double @erf(double %0)
  ret double %2
}

define double @real(double %0, double %1, double %2, double %3) {
  %5 = insertvalue { double, double } undef, double %0, 0
  %6 = insertvalue { double, double } %5, double %1, 1
  %7 = insertvalue { double, double } undef, double %2, 0
  %8 = insertvalue { double, double } %7, double %3, 1
  %9 = fmul double %0, %2
  %10 = fmul double %1, %3
  %11 = fsub double %9, %10
  %12 = fmul double %1, %2
  %13 = fmul double %0, %3
  %14 = fadd double %12, %13
  %15 = insertvalue { double, double } undef, double %11, 0
  %16 = insertvalue { double, double } %15, double %14, 1
  ret double %11
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.exp.f64(double) #1

attributes #0 = { memory(none) }
attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
