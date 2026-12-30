; ModuleID = 'calls.c'
source_filename = "calls.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

$__llvm_profile_raw_version = comdat any

$__profc_A = comdat nodeduplicate

$__profc_B = comdat nodeduplicate

$__profc_score = comdat nodeduplicate

$__llvm_profile_filename = comdat any

@__llvm_profile_raw_version = local_unnamed_addr constant i64 72057594037927944, comdat
@__profc_A = private global [1 x i64] zeroinitializer, section "__llvm_prf_cnts", comdat, align 8
@__profd_A = private global { i64, i64, i64, i8*, i8*, i32, [2 x i16] } { i64 -6336661538222193281, i64 742261418966908927, i64 sub (i64 ptrtoint ([1 x i64]* @__profc_A to i64), i64 ptrtoint ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_A to i64)), i8* bitcast (i64 (i64)* @A to i8*), i8* null, i32 1, [2 x i16] zeroinitializer }, section "__llvm_prf_data", comdat($__profc_A), align 8
@__profc_B = private global [1 x i64] zeroinitializer, section "__llvm_prf_cnts", comdat, align 8
@__profd_B = private global { i64, i64, i64, i8*, i8*, i32, [2 x i16] } { i64 -3838096031965880675, i64 742261418966908927, i64 sub (i64 ptrtoint ([1 x i64]* @__profc_B to i64), i64 ptrtoint ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_B to i64)), i8* bitcast (i64 (i64)* @B to i8*), i8* null, i32 1, [2 x i16] zeroinitializer }, section "__llvm_prf_data", comdat($__profc_B), align 8
@__profc_score = private global [2 x i64] zeroinitializer, section "__llvm_prf_cnts", comdat, align 8
@__profvp_score = private global [1 x i64] zeroinitializer, section "__llvm_prf_vals", comdat($__profc_score), align 8
@__profd_score = private global { i64, i64, i64, i8*, i8*, i32, [2 x i16] } { i64 -4642831859547169590, i64 728453322402006344, i64 sub (i64 ptrtoint ([2 x i64]* @__profc_score to i64), i64 ptrtoint ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_score to i64)), i8* bitcast (i64 (i32, i64 (i64)**)* @score to i8*), i8* bitcast ([1 x i64]* @__profvp_score to i8*), i32 2, [2 x i16] [i16 1, i16 0] }, section "__llvm_prf_data", comdat($__profc_score), align 8
@__llvm_prf_vnodes = private global [10 x { i64, i64, i8* }] zeroinitializer, section "__llvm_prf_vnds"
@__llvm_prf_nm = private constant [19 x i8] c"\09\11x\DAsdtb,N\CE/J\05\00\0A\8F\02\A2", section "__llvm_prf_names", align 1
@__llvm_profile_filename = local_unnamed_addr constant [19 x i8] c"default_%m.profraw\00", comdat
@llvm.used = appending global [2 x i8*] [i8* getelementptr inbounds ([19 x i8], [19 x i8]* @__llvm_prf_nm, i32 0, i32 0), i8* bitcast ([10 x { i64, i64, i8* }]* @__llvm_prf_vnodes to i8*)], section "llvm.metadata"
@llvm.compiler.used = appending global [3 x i8*] [i8* bitcast ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_A to i8*), i8* bitcast ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_B to i8*), i8* bitcast ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_score to i8*)], section "llvm.metadata"

; Function Attrs: mustprogress nofree norecurse nosync nounwind uwtable willreturn
define dso_local i64 @A(i64 noundef returned %0) local_unnamed_addr #0 {
  %2 = load i64, i64* getelementptr inbounds ([1 x i64], [1 x i64]* @__profc_A, i64 0, i64 0), align 8
  %3 = add i64 %2, 1
  store i64 %3, i64* getelementptr inbounds ([1 x i64], [1 x i64]* @__profc_A, i64 0, i64 0), align 8
  ret i64 %0
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind uwtable willreturn
define dso_local i64 @B(i64 noundef %0) local_unnamed_addr #0 {
  %2 = load i64, i64* getelementptr inbounds ([1 x i64], [1 x i64]* @__profc_B, i64 0, i64 0), align 8
  %3 = add i64 %2, 1
  store i64 %3, i64* getelementptr inbounds ([1 x i64], [1 x i64]* @__profc_B, i64 0, i64 0), align 8
  %4 = mul nsw i64 %0, 3
  ret i64 %4
}

; Function Attrs: nounwind uwtable
define dso_local i64 @score(i32 noundef %0, i64 (i64)** nocapture noundef readonly %1) local_unnamed_addr #1 {
  %3 = load i64, i64* getelementptr inbounds ([2 x i64], [2 x i64]* @__profc_score, i64 0, i64 1), align 8
  %4 = add i64 %3, 1
  store i64 %4, i64* getelementptr inbounds ([2 x i64], [2 x i64]* @__profc_score, i64 0, i64 1), align 8
  %5 = icmp sgt i32 %0, 0
  br i1 %5, label %6, label %11

6:                                                ; preds = %2
  %7 = zext i32 %0 to i64
  br label %13

8:                                                ; preds = %13
  %9 = load i64, i64* getelementptr inbounds ([2 x i64], [2 x i64]* @__profc_score, i64 0, i64 0), align 8
  %10 = add i64 %9, %7
  store i64 %10, i64* getelementptr inbounds ([2 x i64], [2 x i64]* @__profc_score, i64 0, i64 0), align 8
  br label %11

11:                                               ; preds = %8, %2
  %12 = phi i64 [ %24, %8 ], [ 0, %2 ]
  ret i64 %12

13:                                               ; preds = %6, %13
  %14 = phi i64 [ %16, %13 ], [ 0, %6 ]
  %15 = phi i64 [ %24, %13 ], [ 0, %6 ]
  %16 = add nuw nsw i64 %14, 1
  %17 = shl nuw nsw i64 %14, 1
  %18 = or i64 %17, 1
  %19 = trunc i64 %14 to i32
  tail call void @emit(i32 noundef %19) #3
  %20 = getelementptr inbounds i64 (i64)*, i64 (i64)** %1, i64 %14
  %21 = load i64 (i64)*, i64 (i64)** %20, align 8, !tbaa !5
  %22 = ptrtoint i64 (i64)* %21 to i64
  tail call void @__llvm_profile_instrument_target(i64 %22, i8* bitcast ({ i64, i64, i64, i8*, i8*, i32, [2 x i16] }* @__profd_score to i8*), i32 0) #3
  %23 = tail call i64 %21(i64 noundef %18) #3
  %24 = add nsw i64 %23, %15
  %25 = icmp eq i64 %16, %7
  br i1 %25, label %8, label %13, !llvm.loop !9
}

declare void @emit(i32 noundef) local_unnamed_addr #2

declare void @__llvm_profile_instrument_target(i64, i8*, i32) local_unnamed_addr

attributes #0 = { mustprogress nofree norecurse nosync nounwind uwtable willreturn "frame-pointer"="none" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { nounwind uwtable "frame-pointer"="none" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #2 = { "frame-pointer"="none" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{!"Ubuntu clang version 14.0.0-1ubuntu1.1"}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.mustprogress"}
