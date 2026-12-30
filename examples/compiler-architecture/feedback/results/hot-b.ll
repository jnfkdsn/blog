; ModuleID = 'calls.c'
source_filename = "calls.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: inlinehint mustprogress nofree norecurse nosync nounwind readnone uwtable willreturn
define dso_local i64 @A(i64 noundef returned %0) local_unnamed_addr #0 !prof !38 {
  ret i64 %0
}

; Function Attrs: inlinehint mustprogress nofree norecurse nosync nounwind readnone uwtable willreturn
define dso_local i64 @B(i64 noundef %0) local_unnamed_addr #0 !prof !39 {
  %2 = mul nsw i64 %0, 3
  ret i64 %2
}

; Function Attrs: inlinehint nounwind uwtable
define dso_local i64 @score(i32 noundef %0, i64 (i64)** nocapture noundef readonly %1) local_unnamed_addr #1 !prof !38 {
  %3 = icmp sgt i32 %0, 0
  br i1 %3, label %4, label %6, !prof !40

4:                                                ; preds = %2
  %5 = zext i32 %0 to i64
  br label %8

6:                                                ; preds = %21, %2
  %7 = phi i64 [ 0, %2 ], [ %23, %21 ]
  ret i64 %7

8:                                                ; preds = %4, %21
  %9 = phi i64 [ 0, %4 ], [ %24, %21 ]
  %10 = phi i64 [ 0, %4 ], [ %23, %21 ]
  %11 = shl nuw nsw i64 %9, 1
  %12 = or i64 %11, 1
  %13 = trunc i64 %9 to i32
  tail call void @emit(i32 noundef %13) #3
  %14 = getelementptr inbounds i64 (i64)*, i64 (i64)** %1, i64 %9
  %15 = load i64 (i64)*, i64 (i64)** %14, align 8, !tbaa !41
  %16 = icmp eq i64 (i64)* %15, @B
  br i1 %16, label %17, label %19, !prof !45

17:                                               ; preds = %8
  %18 = mul nuw nsw i64 %12, 3
  br label %21

19:                                               ; preds = %8
  %20 = tail call i64 %15(i64 noundef %12) #3, !prof !46
  br label %21

21:                                               ; preds = %19, %17
  %22 = phi i64 [ %20, %19 ], [ %18, %17 ]
  %23 = add nsw i64 %22, %10
  %24 = add nuw nsw i64 %9, 1
  %25 = icmp eq i64 %24, %5
  br i1 %25, label %6, label %8, !prof !47, !llvm.loop !48
}

declare void @emit(i32 noundef) local_unnamed_addr #2

attributes #0 = { inlinehint mustprogress nofree norecurse nosync nounwind readnone uwtable willreturn "frame-pointer"="none" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { inlinehint nounwind uwtable "frame-pointer"="none" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #2 = { "frame-pointer"="none" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !33}
!llvm.ident = !{!37}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{i32 1, !"ProfileSummary", !5}
!5 = !{!6, !7, !8, !9, !10, !11, !12, !13, !14, !15}
!6 = !{!"ProfileFormat", !"InstrProf"}
!7 = !{!"TotalCount", i64 19671}
!8 = !{!"MaxCount", i64 6400}
!9 = !{!"MaxInternalCount", i64 100}
!10 = !{!"MaxFunctionCount", i64 6400}
!11 = !{!"NumCounts", i64 17}
!12 = !{!"NumFunctions", i64 5}
!13 = !{!"IsPartialProfile", i64 0}
!14 = !{!"PartialProfileRatio", double 0.000000e+00}
!15 = !{!"DetailedSummary", !16}
!16 = !{!17, !18, !19, !20, !21, !22, !23, !24, !25, !26, !27, !28, !29, !30, !31, !32}
!17 = !{i32 10000, i64 6400, i32 2}
!18 = !{i32 100000, i64 6400, i32 2}
!19 = !{i32 200000, i64 6400, i32 2}
!20 = !{i32 300000, i64 6400, i32 2}
!21 = !{i32 400000, i64 6400, i32 2}
!22 = !{i32 500000, i64 6400, i32 2}
!23 = !{i32 600000, i64 6400, i32 2}
!24 = !{i32 700000, i64 6300, i32 3}
!25 = !{i32 800000, i64 6300, i32 3}
!26 = !{i32 900000, i64 6300, i32 3}
!27 = !{i32 950000, i64 6300, i32 3}
!28 = !{i32 990000, i64 100, i32 8}
!29 = !{i32 999000, i64 64, i32 9}
!30 = !{i32 999900, i64 1, i32 16}
!31 = !{i32 999990, i64 1, i32 16}
!32 = !{i32 999999, i64 1, i32 16}
!33 = !{i32 5, !"CG Profile", !34}
!34 = !{!35, !36}
!35 = !{i64 (i32, i64 (i64)**)* @score, void (i32)* @emit, i64 6488}
!36 = !{i64 (i32, i64 (i64)**)* @score, i64 (i64)* @A, i64 100}
!37 = !{!"Ubuntu clang version 14.0.0-1ubuntu1.1"}
!38 = !{!"function_entry_count", i64 100}
!39 = !{!"function_entry_count", i64 12}
!40 = !{!"branch_weights", i32 6400, i32 100}
!41 = !{!42, !42, i64 0}
!42 = !{!"any pointer", !43, i64 0}
!43 = !{!"omnipotent char", !44, i64 0}
!44 = !{!"Simple C/C++ TBAA"}
!45 = !{!"branch_weights", i32 6300, i32 100}
!46 = !{!"VP", i32 0, i64 100, i64 -6336661538222193281, i64 100}
!47 = !{!"branch_weights", i32 100, i32 6400}
!48 = distinct !{!48, !49}
!49 = !{!"llvm.loop.mustprogress"}
