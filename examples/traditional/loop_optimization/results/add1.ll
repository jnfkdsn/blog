; ModuleID = 'add1.c'
source_filename = "add1.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind uwtable
define dso_local void @add1(i32* nocapture noundef writeonly %y, i32* nocapture noundef readonly %x, i32 noundef %n) local_unnamed_addr #0 !dbg !8 {
entry:
  %cmp7 = icmp sgt i32 %n, 0, !dbg !11
  br i1 %cmp7, label %for.body.preheader, label %for.cond.cleanup, !dbg !12

for.body.preheader:                               ; preds = %entry
  %wide.trip.count = zext i32 %n to i64, !dbg !11
  %min.iters.check = icmp ult i32 %n, 4, !dbg !12
  br i1 %min.iters.check, label %for.body.preheader15, label %vector.memcheck, !dbg !12

vector.memcheck:                                  ; preds = %for.body.preheader
  %scevgep = getelementptr i32, i32* %y, i64 %wide.trip.count, !dbg !12
  %scevgep13 = getelementptr i32, i32* %x, i64 %wide.trip.count, !dbg !12
  %bound0 = icmp ugt i32* %scevgep13, %y, !dbg !12
  %bound1 = icmp ugt i32* %scevgep, %x, !dbg !12
  %found.conflict = and i1 %bound0, %bound1, !dbg !12
  br i1 %found.conflict, label %for.body.preheader15, label %vector.ph, !dbg !12

vector.ph:                                        ; preds = %vector.memcheck
  %n.vec = and i64 %wide.trip.count, 4294967292, !dbg !12
  br label %vector.body, !dbg !12

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ], !dbg !13
  %0 = getelementptr inbounds i32, i32* %x, i64 %index, !dbg !13
  %1 = bitcast i32* %0 to <4 x i32>*, !dbg !14
  %wide.load = load <4 x i32>, <4 x i32>* %1, align 4, !dbg !14, !tbaa !15, !alias.scope !19
  %2 = add nsw <4 x i32> %wide.load, <i32 1, i32 1, i32 1, i32 1>, !dbg !22
  %3 = getelementptr inbounds i32, i32* %y, i64 %index, !dbg !13
  %4 = bitcast i32* %3 to <4 x i32>*, !dbg !23
  store <4 x i32> %2, <4 x i32>* %4, align 4, !dbg !23, !tbaa !15, !alias.scope !24, !noalias !19
  %index.next = add nuw i64 %index, 4, !dbg !13
  %5 = icmp eq i64 %index.next, %n.vec, !dbg !13
  br i1 %5, label %middle.block, label %vector.body, !dbg !13, !llvm.loop !26

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %n.vec, %wide.trip.count, !dbg !12
  br i1 %cmp.n, label %for.cond.cleanup, label %for.body.preheader15, !dbg !12

for.body.preheader15:                             ; preds = %vector.memcheck, %for.body.preheader, %middle.block
  %indvars.iv.ph = phi i64 [ 0, %vector.memcheck ], [ 0, %for.body.preheader ], [ %n.vec, %middle.block ]
  br label %for.body, !dbg !12

for.cond.cleanup:                                 ; preds = %for.body, %middle.block, %entry
  ret void, !dbg !31

for.body:                                         ; preds = %for.body.preheader15, %for.body
  %indvars.iv = phi i64 [ %indvars.iv.next, %for.body ], [ %indvars.iv.ph, %for.body.preheader15 ]
  %arrayidx = getelementptr inbounds i32, i32* %x, i64 %indvars.iv, !dbg !14
  %6 = load i32, i32* %arrayidx, align 4, !dbg !14, !tbaa !15
  %add = add nsw i32 %6, 1, !dbg !22
  %arrayidx2 = getelementptr inbounds i32, i32* %y, i64 %indvars.iv, !dbg !32
  store i32 %add, i32* %arrayidx2, align 4, !dbg !23, !tbaa !15
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1, !dbg !13
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count, !dbg !11
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !dbg !12, !llvm.loop !33
}

attributes #0 = { nofree norecurse nosync nounwind uwtable "frame-pointer"="none" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5, !6}
!llvm.ident = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "Ubuntu clang version 14.0.0-1ubuntu1.1", isOptimized: true, runtimeVersion: 0, emissionKind: NoDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "add1.c", directory: ".")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"PIC Level", i32 2}
!5 = !{i32 7, !"PIE Level", i32 2}
!6 = !{i32 7, !"uwtable", i32 1}
!7 = !{!"Ubuntu clang version 14.0.0-1ubuntu1.1"}
!8 = distinct !DISubprogram(name: "add1", scope: !1, file: !1, line: 1, type: !9, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !10)
!9 = !DISubroutineType(types: !10)
!10 = !{}
!11 = !DILocation(line: 3, column: 23, scope: !8)
!12 = !DILocation(line: 3, column: 5, scope: !8)
!13 = !DILocation(line: 3, column: 28, scope: !8)
!14 = !DILocation(line: 4, column: 16, scope: !8)
!15 = !{!16, !16, i64 0}
!16 = !{!"int", !17, i64 0}
!17 = !{!"omnipotent char", !18, i64 0}
!18 = !{!"Simple C/C++ TBAA"}
!19 = !{!20}
!20 = distinct !{!20, !21}
!21 = distinct !{!21, !"LVerDomain"}
!22 = !DILocation(line: 4, column: 21, scope: !8)
!23 = !DILocation(line: 4, column: 14, scope: !8)
!24 = !{!25}
!25 = distinct !{!25, !21}
!26 = distinct !{!26, !12, !27, !28, !29, !30}
!27 = !DILocation(line: 4, column: 23, scope: !8)
!28 = !{!"llvm.loop.mustprogress"}
!29 = !{!"llvm.loop.unroll.disable"}
!30 = !{!"llvm.loop.isvectorized", i32 1}
!31 = !DILocation(line: 5, column: 1, scope: !8)
!32 = !DILocation(line: 4, column: 9, scope: !8)
!33 = distinct !{!33, !12, !27, !28, !29, !30}
