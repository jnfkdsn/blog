; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

@assert_msg_6 = private constant [11 x i8] c"N mismatch\00"
@assert_msg_5 = private constant [11 x i8] c"N mismatch\00"
@assert_msg_4 = private constant [11 x i8] c"K mismatch\00"
@assert_msg_3 = private constant [11 x i8] c"M mismatch\00"
@assert_msg_2 = private constant [11 x i8] c"N mismatch\00"
@assert_msg_1 = private constant [11 x i8] c"N mismatch\00"
@assert_msg_0 = private constant [11 x i8] c"K mismatch\00"
@assert_msg = private constant [11 x i8] c"M mismatch\00"
@__constant_3xi32 = private constant [3 x i32] [i32 10, i32 -2, i32 4], align 64
@__constant_2x3xi32_0 = private constant [2 x [3 x i32]] [[3 x i32] [i32 5, i32 6, i32 7], [3 x i32] [i32 8, i32 9, i32 10]], align 64
@__constant_2x3xi32 = private constant [2 x [3 x i32]] [[3 x i32] [i32 2, i32 0, i32 -1], [3 x i32] [i32 1, i32 3, i32 2]], align 64
@__constant_2x2xi32 = private constant [2 x [2 x i32]] [[2 x i32] [i32 1, i32 2], [2 x i32] [i32 3, i32 4]], align 64

declare void @free(ptr)

declare void @memrefCopy(i64, ptr, ptr)

declare ptr @malloc(i64)

declare void @abort()

declare void @puts(ptr)

define { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } @both(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %14, ptr %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr %21, ptr %22, i64 %23, i64 %24, i64 %25) {
  %27 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %21, 0
  %28 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %27, ptr %22, 1
  %29 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %28, i64 %23, 2
  %30 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %29, i64 %24, 3, 0
  %31 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, i64 %25, 4, 0
  %32 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %7, 0
  %33 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %32, ptr %8, 1
  %34 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %33, i64 %9, 2
  %35 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %34, i64 %10, 3, 0
  %36 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %35, i64 %12, 4, 0
  %37 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %36, i64 %11, 3, 1
  %38 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %37, i64 %13, 4, 1
  %39 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %14, 0
  %40 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, ptr %15, 1
  %41 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %40, i64 %16, 2
  %42 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %41, i64 %17, 3, 0
  %43 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %42, i64 %19, 4, 0
  %44 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %43, i64 %18, 3, 1
  %45 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %44, i64 %20, 4, 1
  %46 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %0, 0
  %47 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, ptr %1, 1
  %48 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, i64 %2, 2
  %49 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %48, i64 %3, 3, 0
  %50 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %49, i64 %5, 4, 0
  %51 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %50, i64 %4, 3, 1
  %52 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %51, i64 %6, 4, 1
  %53 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 3, 0
  %54 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, 3, 0
  %55 = icmp eq i64 %53, %54
  br i1 %55, label %56, label %204

56:                                               ; preds = %26
  %57 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 3, 1
  %58 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 0
  %59 = icmp eq i64 %57, %58
  br i1 %59, label %60, label %205

60:                                               ; preds = %56
  %61 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 1
  %62 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, 3, 1
  %63 = icmp eq i64 %61, %62
  br i1 %63, label %64, label %206

64:                                               ; preds = %60
  %65 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 3, 0
  %66 = icmp eq i64 %61, %65
  br i1 %66, label %67, label %207

67:                                               ; preds = %64
  %68 = mul i64 %62, %54
  %69 = getelementptr i32, ptr null, i64 %68
  %70 = ptrtoint ptr %69 to i64
  %71 = add i64 %70, 64
  %72 = call ptr @malloc(i64 %71)
  %73 = ptrtoint ptr %72 to i64
  %74 = add i64 %73, 63
  %75 = urem i64 %74, 64
  %76 = sub i64 %74, %75
  %77 = inttoptr i64 %76 to ptr
  %78 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %72, 0
  %79 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %78, ptr %77, 1
  %80 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %79, i64 0, 2
  %81 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %80, i64 %54, 3, 0
  %82 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %81, i64 %62, 3, 1
  %83 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %82, i64 %62, 4, 0
  %84 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %83, i64 1, 4, 1
  %85 = call ptr @llvm.stacksave.p0()
  %86 = alloca { ptr, ptr, i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, ptr %86, align 8
  %87 = insertvalue { i64, ptr } { i64 2, ptr undef }, ptr %86, 1
  %88 = alloca { ptr, ptr, i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, ptr %88, align 8
  %89 = insertvalue { i64, ptr } { i64 2, ptr undef }, ptr %88, 1
  %90 = alloca { i64, ptr }, i64 1, align 8
  store { i64, ptr } %87, ptr %90, align 8
  %91 = alloca { i64, ptr }, i64 1, align 8
  store { i64, ptr } %89, ptr %91, align 8
  call void @memrefCopy(i64 ptrtoint (ptr getelementptr (i32, ptr null, i32 1) to i64), ptr %90, ptr %91)
  call void @llvm.stackrestore.p0(ptr %85)
  br label %92

92:                                               ; preds = %140, %67
  %93 = phi i64 [ %141, %140 ], [ 0, %67 ]
  %94 = icmp slt i64 %93, %53
  br i1 %94, label %95, label %142

95:                                               ; preds = %92
  br label %96

96:                                               ; preds = %138, %95
  %97 = phi i64 [ %139, %138 ], [ 0, %95 ]
  %98 = icmp slt i64 %97, %61
  br i1 %98, label %99, label %140

99:                                               ; preds = %96
  br label %100

100:                                              ; preds = %103, %99
  %101 = phi i64 [ %137, %103 ], [ 0, %99 ]
  %102 = icmp slt i64 %101, %57
  br i1 %102, label %103, label %138

103:                                              ; preds = %100
  %104 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 1
  %105 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 2
  %106 = getelementptr i32, ptr %104, i64 %105
  %107 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 4, 0
  %108 = mul i64 %93, %107
  %109 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 4, 1
  %110 = mul i64 %101, %109
  %111 = add i64 %108, %110
  %112 = getelementptr i32, ptr %106, i64 %111
  %113 = load i32, ptr %112, align 4
  %114 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 1
  %115 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 2
  %116 = getelementptr i32, ptr %114, i64 %115
  %117 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 0
  %118 = mul i64 %101, %117
  %119 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 1
  %120 = mul i64 %97, %119
  %121 = add i64 %118, %120
  %122 = getelementptr i32, ptr %116, i64 %121
  %123 = load i32, ptr %122, align 4
  %124 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %125 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %126 = mul i64 %93, %125
  %127 = add i64 %126, %97
  %128 = getelementptr i32, ptr %124, i64 %127
  %129 = load i32, ptr %128, align 4
  %130 = mul i32 %113, %123
  %131 = add i32 %129, %130
  %132 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %133 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %134 = mul i64 %93, %133
  %135 = add i64 %134, %97
  %136 = getelementptr i32, ptr %132, i64 %135
  store i32 %131, ptr %136, align 4
  %137 = add i64 %101, 1
  br label %100

138:                                              ; preds = %100
  %139 = add i64 %97, 1
  br label %96

140:                                              ; preds = %96
  %141 = add i64 %93, 1
  br label %92

142:                                              ; preds = %92
  %143 = mul i64 %62, %54
  %144 = getelementptr i32, ptr null, i64 %143
  %145 = ptrtoint ptr %144 to i64
  %146 = add i64 %145, 64
  %147 = call ptr @malloc(i64 %146)
  %148 = ptrtoint ptr %147 to i64
  %149 = add i64 %148, 63
  %150 = urem i64 %149, 64
  %151 = sub i64 %149, %150
  %152 = inttoptr i64 %151 to ptr
  %153 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %147, 0
  %154 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %153, ptr %152, 1
  %155 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %154, i64 0, 2
  %156 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %155, i64 %54, 3, 0
  %157 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %156, i64 %62, 3, 1
  %158 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %157, i64 %62, 4, 0
  %159 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %158, i64 1, 4, 1
  %160 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 3, 0
  %161 = mul i64 1, %160
  %162 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 3, 1
  %163 = mul i64 %161, %162
  %164 = mul i64 %163, ptrtoint (ptr getelementptr (i32, ptr null, i32 1) to i64)
  %165 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %166 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 2
  %167 = getelementptr i32, ptr %165, i64 %166
  %168 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 1
  %169 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 2
  %170 = getelementptr i32, ptr %168, i64 %169
  call void @llvm.memcpy.p0.p0.i64(ptr %170, ptr %167, i64 %164, i1 false)
  br label %171

171:                                              ; preds = %199, %142
  %172 = phi i64 [ %200, %199 ], [ 0, %142 ]
  %173 = icmp slt i64 %172, %54
  br i1 %173, label %174, label %201

174:                                              ; preds = %171
  br label %175

175:                                              ; preds = %178, %174
  %176 = phi i64 [ %198, %178 ], [ 0, %174 ]
  %177 = icmp slt i64 %176, %65
  br i1 %177, label %178, label %199

178:                                              ; preds = %175
  %179 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 1
  %180 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 2
  %181 = getelementptr i32, ptr %179, i64 %180
  %182 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 4, 0
  %183 = mul i64 %176, %182
  %184 = getelementptr i32, ptr %181, i64 %183
  %185 = load i32, ptr %184, align 4
  %186 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 1
  %187 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 4, 0
  %188 = mul i64 %172, %187
  %189 = add i64 %188, %176
  %190 = getelementptr i32, ptr %186, i64 %189
  %191 = load i32, ptr %190, align 4
  %192 = add i32 %191, %185
  %193 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 1
  %194 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 4, 0
  %195 = mul i64 %172, %194
  %196 = add i64 %195, %176
  %197 = getelementptr i32, ptr %193, i64 %196
  store i32 %192, ptr %197, align 4
  %198 = add i64 %176, 1
  br label %175

199:                                              ; preds = %175
  %200 = add i64 %172, 1
  br label %171

201:                                              ; preds = %171
  %202 = insertvalue { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } undef, { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 0
  %203 = insertvalue { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } %202, { ptr, ptr, i64, [2 x i64], [2 x i64] } %159, 1
  ret { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } %203

204:                                              ; preds = %26
  call void @puts(ptr @assert_msg)
  call void @abort()
  unreachable

205:                                              ; preds = %56
  call void @puts(ptr @assert_msg_0)
  call void @abort()
  unreachable

206:                                              ; preds = %60
  call void @puts(ptr @assert_msg_1)
  call void @abort()
  unreachable

207:                                              ; preds = %64
  call void @puts(ptr @assert_msg_2)
  call void @abort()
  unreachable
}

define void @_mlir_ciface_both(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4) {
  %6 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %1, align 8
  %7 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 0
  %8 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 1
  %9 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 2
  %10 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 3, 0
  %11 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 3, 1
  %12 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 4, 0
  %13 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 4, 1
  %14 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %2, align 8
  %15 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 0
  %16 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 1
  %17 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 2
  %18 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 3, 0
  %19 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 3, 1
  %20 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 4, 0
  %21 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 4, 1
  %22 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %3, align 8
  %23 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 0
  %24 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 1
  %25 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 2
  %26 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 3, 0
  %27 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 3, 1
  %28 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 4, 0
  %29 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 4, 1
  %30 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %4, align 8
  %31 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 0
  %32 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 1
  %33 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 2
  %34 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 3, 0
  %35 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 4, 0
  %36 = call { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } @both(ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %15, ptr %16, i64 %17, i64 %18, i64 %19, i64 %20, i64 %21, ptr %23, ptr %24, i64 %25, i64 %26, i64 %27, i64 %28, i64 %29, ptr %31, ptr %32, i64 %33, i64 %34, i64 %35)
  store { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } %36, ptr %0, align 8
  ret void
}

define { ptr, ptr, i64, [2 x i64], [2 x i64] } @last(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %14, ptr %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr %21, ptr %22, i64 %23, i64 %24, i64 %25) {
  %27 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %21, 0
  %28 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %27, ptr %22, 1
  %29 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %28, i64 %23, 2
  %30 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %29, i64 %24, 3, 0
  %31 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, i64 %25, 4, 0
  %32 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %7, 0
  %33 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %32, ptr %8, 1
  %34 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %33, i64 %9, 2
  %35 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %34, i64 %10, 3, 0
  %36 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %35, i64 %12, 4, 0
  %37 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %36, i64 %11, 3, 1
  %38 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %37, i64 %13, 4, 1
  %39 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %14, 0
  %40 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, ptr %15, 1
  %41 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %40, i64 %16, 2
  %42 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %41, i64 %17, 3, 0
  %43 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %42, i64 %19, 4, 0
  %44 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %43, i64 %18, 3, 1
  %45 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %44, i64 %20, 4, 1
  %46 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %0, 0
  %47 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, ptr %1, 1
  %48 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, i64 %2, 2
  %49 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %48, i64 %3, 3, 0
  %50 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %49, i64 %5, 4, 0
  %51 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %50, i64 %4, 3, 1
  %52 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %51, i64 %6, 4, 1
  %53 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 3, 0
  %54 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, 3, 0
  %55 = icmp eq i64 %53, %54
  br i1 %55, label %56, label %174

56:                                               ; preds = %26
  %57 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 3, 1
  %58 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 0
  %59 = icmp eq i64 %57, %58
  br i1 %59, label %60, label %175

60:                                               ; preds = %56
  %61 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 1
  %62 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, 3, 1
  %63 = icmp eq i64 %61, %62
  br i1 %63, label %64, label %176

64:                                               ; preds = %60
  %65 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 3, 0
  %66 = icmp eq i64 %61, %65
  br i1 %66, label %67, label %177

67:                                               ; preds = %64
  %68 = mul i64 %62, %54
  %69 = getelementptr i32, ptr null, i64 %68
  %70 = ptrtoint ptr %69 to i64
  %71 = add i64 %70, 64
  %72 = call ptr @malloc(i64 %71)
  %73 = ptrtoint ptr %72 to i64
  %74 = add i64 %73, 63
  %75 = urem i64 %74, 64
  %76 = sub i64 %74, %75
  %77 = inttoptr i64 %76 to ptr
  %78 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %72, 0
  %79 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %78, ptr %77, 1
  %80 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %79, i64 0, 2
  %81 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %80, i64 %54, 3, 0
  %82 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %81, i64 %62, 3, 1
  %83 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %82, i64 %62, 4, 0
  %84 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %83, i64 1, 4, 1
  %85 = call ptr @llvm.stacksave.p0()
  %86 = alloca { ptr, ptr, i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %45, ptr %86, align 8
  %87 = insertvalue { i64, ptr } { i64 2, ptr undef }, ptr %86, 1
  %88 = alloca { ptr, ptr, i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, ptr %88, align 8
  %89 = insertvalue { i64, ptr } { i64 2, ptr undef }, ptr %88, 1
  %90 = alloca { i64, ptr }, i64 1, align 8
  store { i64, ptr } %87, ptr %90, align 8
  %91 = alloca { i64, ptr }, i64 1, align 8
  store { i64, ptr } %89, ptr %91, align 8
  call void @memrefCopy(i64 ptrtoint (ptr getelementptr (i32, ptr null, i32 1) to i64), ptr %90, ptr %91)
  call void @llvm.stackrestore.p0(ptr %85)
  br label %92

92:                                               ; preds = %140, %67
  %93 = phi i64 [ %141, %140 ], [ 0, %67 ]
  %94 = icmp slt i64 %93, %53
  br i1 %94, label %95, label %142

95:                                               ; preds = %92
  br label %96

96:                                               ; preds = %138, %95
  %97 = phi i64 [ %139, %138 ], [ 0, %95 ]
  %98 = icmp slt i64 %97, %61
  br i1 %98, label %99, label %140

99:                                               ; preds = %96
  br label %100

100:                                              ; preds = %103, %99
  %101 = phi i64 [ %137, %103 ], [ 0, %99 ]
  %102 = icmp slt i64 %101, %57
  br i1 %102, label %103, label %138

103:                                              ; preds = %100
  %104 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 1
  %105 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 2
  %106 = getelementptr i32, ptr %104, i64 %105
  %107 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 4, 0
  %108 = mul i64 %93, %107
  %109 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %52, 4, 1
  %110 = mul i64 %101, %109
  %111 = add i64 %108, %110
  %112 = getelementptr i32, ptr %106, i64 %111
  %113 = load i32, ptr %112, align 4
  %114 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 1
  %115 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 2
  %116 = getelementptr i32, ptr %114, i64 %115
  %117 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 0
  %118 = mul i64 %101, %117
  %119 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 1
  %120 = mul i64 %97, %119
  %121 = add i64 %118, %120
  %122 = getelementptr i32, ptr %116, i64 %121
  %123 = load i32, ptr %122, align 4
  %124 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %125 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %126 = mul i64 %93, %125
  %127 = add i64 %126, %97
  %128 = getelementptr i32, ptr %124, i64 %127
  %129 = load i32, ptr %128, align 4
  %130 = mul i32 %113, %123
  %131 = add i32 %129, %130
  %132 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %133 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %134 = mul i64 %93, %133
  %135 = add i64 %134, %97
  %136 = getelementptr i32, ptr %132, i64 %135
  store i32 %131, ptr %136, align 4
  %137 = add i64 %101, 1
  br label %100

138:                                              ; preds = %100
  %139 = add i64 %97, 1
  br label %96

140:                                              ; preds = %96
  %141 = add i64 %93, 1
  br label %92

142:                                              ; preds = %92
  br label %143

143:                                              ; preds = %171, %142
  %144 = phi i64 [ %172, %171 ], [ 0, %142 ]
  %145 = icmp slt i64 %144, %54
  br i1 %145, label %146, label %173

146:                                              ; preds = %143
  br label %147

147:                                              ; preds = %150, %146
  %148 = phi i64 [ %170, %150 ], [ 0, %146 ]
  %149 = icmp slt i64 %148, %65
  br i1 %149, label %150, label %171

150:                                              ; preds = %147
  %151 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 1
  %152 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 2
  %153 = getelementptr i32, ptr %151, i64 %152
  %154 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, 4, 0
  %155 = mul i64 %148, %154
  %156 = getelementptr i32, ptr %153, i64 %155
  %157 = load i32, ptr %156, align 4
  %158 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %159 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %160 = mul i64 %144, %159
  %161 = add i64 %160, %148
  %162 = getelementptr i32, ptr %158, i64 %161
  %163 = load i32, ptr %162, align 4
  %164 = add i32 %163, %157
  %165 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 1
  %166 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, 4, 0
  %167 = mul i64 %144, %166
  %168 = add i64 %167, %148
  %169 = getelementptr i32, ptr %165, i64 %168
  store i32 %164, ptr %169, align 4
  %170 = add i64 %148, 1
  br label %147

171:                                              ; preds = %147
  %172 = add i64 %144, 1
  br label %143

173:                                              ; preds = %143
  ret { ptr, ptr, i64, [2 x i64], [2 x i64] } %84

174:                                              ; preds = %26
  call void @puts(ptr @assert_msg_3)
  call void @abort()
  unreachable

175:                                              ; preds = %56
  call void @puts(ptr @assert_msg_4)
  call void @abort()
  unreachable

176:                                              ; preds = %60
  call void @puts(ptr @assert_msg_5)
  call void @abort()
  unreachable

177:                                              ; preds = %64
  call void @puts(ptr @assert_msg_6)
  call void @abort()
  unreachable
}

define void @_mlir_ciface_last(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4) {
  %6 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %1, align 8
  %7 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 0
  %8 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 1
  %9 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 2
  %10 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 3, 0
  %11 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 3, 1
  %12 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 4, 0
  %13 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, 4, 1
  %14 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %2, align 8
  %15 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 0
  %16 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 1
  %17 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 2
  %18 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 3, 0
  %19 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 3, 1
  %20 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 4, 0
  %21 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, 4, 1
  %22 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %3, align 8
  %23 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 0
  %24 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 1
  %25 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 2
  %26 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 3, 0
  %27 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 3, 1
  %28 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 4, 0
  %29 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, 4, 1
  %30 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %4, align 8
  %31 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 0
  %32 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 1
  %33 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 2
  %34 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 3, 0
  %35 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 4, 0
  %36 = call { ptr, ptr, i64, [2 x i64], [2 x i64] } @last(ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %15, ptr %16, i64 %17, i64 %18, i64 %19, i64 %20, i64 %21, ptr %23, ptr %24, i64 %25, i64 %26, i64 %27, i64 %28, i64 %29, ptr %31, ptr %32, i64 %33, i64 %34, i64 %35)
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %36, ptr %0, align 8
  ret void
}

define i32 @probe() {
  %1 = call { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } @both(ptr inttoptr (i64 3735928559 to ptr), ptr @__constant_2x2xi32, i64 0, i64 2, i64 2, i64 2, i64 1, ptr inttoptr (i64 3735928559 to ptr), ptr @__constant_2x3xi32, i64 0, i64 2, i64 3, i64 3, i64 1, ptr inttoptr (i64 3735928559 to ptr), ptr @__constant_2x3xi32_0, i64 0, i64 2, i64 3, i64 3, i64 1, ptr inttoptr (i64 3735928559 to ptr), ptr @__constant_3xi32, i64 0, i64 3, i64 1)
  %2 = extractvalue { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } %1, 0
  %3 = extractvalue { { ptr, ptr, i64, [2 x i64], [2 x i64] }, { ptr, ptr, i64, [2 x i64], [2 x i64] } } %1, 1
  %4 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 1
  %5 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 4, 0
  %6 = mul i64 1, %5
  %7 = add i64 %6, 0
  %8 = getelementptr i32, ptr %4, i64 %7
  %9 = load i32, ptr %8, align 4
  %10 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 1
  %11 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 4, 0
  %12 = mul i64 1, %11
  %13 = add i64 %12, 0
  %14 = getelementptr i32, ptr %10, i64 %13
  %15 = load i32, ptr %14, align 4
  %16 = add i32 %9, %15
  %17 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 0
  %18 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 1
  %19 = insertvalue { ptr, ptr, i64 } undef, ptr %17, 0
  %20 = insertvalue { ptr, ptr, i64 } %19, ptr %18, 1
  %21 = insertvalue { ptr, ptr, i64 } %20, i64 0, 2
  %22 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 2
  %23 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 3, 0
  %24 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 3, 1
  %25 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 4, 0
  %26 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 4, 1
  %27 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 0
  %28 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 1
  %29 = insertvalue { ptr, ptr, i64 } undef, ptr %27, 0
  %30 = insertvalue { ptr, ptr, i64 } %29, ptr %28, 1
  %31 = insertvalue { ptr, ptr, i64 } %30, i64 0, 2
  %32 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 2
  %33 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 3, 0
  %34 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 3, 1
  %35 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 4, 0
  %36 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 4, 1
  %37 = call ptr @malloc(i64 ptrtoint (ptr getelementptr (i64, ptr null, i64 2) to i64))
  %38 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %37, 0
  %39 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %38, ptr %37, 1
  %40 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %39, i64 0, 2
  %41 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %40, i64 2, 3, 0
  %42 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %41, i64 1, 4, 0
  %43 = call ptr @malloc(i64 ptrtoint (ptr getelementptr (i1, ptr null, i64 2) to i64))
  %44 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %43, 0
  %45 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %44, ptr %43, 1
  %46 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %45, i64 0, 2
  %47 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %46, i64 2, 3, 0
  %48 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %47, i64 1, 4, 0
  %49 = call ptr @malloc(i64 0)
  %50 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %49, 0
  %51 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %50, ptr %49, 1
  %52 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %51, i64 0, 2
  %53 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %52, i64 0, 3, 0
  %54 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %53, i64 1, 4, 0
  %55 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %2, 1
  %56 = ptrtoint ptr %55 to i64
  %57 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 1
  %58 = getelementptr i64, ptr %57, i64 0
  store i64 %56, ptr %58, align 4
  %59 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %3, 1
  %60 = ptrtoint ptr %59 to i64
  %61 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 1
  %62 = getelementptr i64, ptr %61, i64 1
  store i64 %60, ptr %62, align 4
  %63 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 1
  %64 = getelementptr i1, ptr %63, i64 0
  store i1 true, ptr %64, align 1
  %65 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 1
  %66 = getelementptr i1, ptr %65, i64 1
  store i1 true, ptr %66, align 1
  %67 = call ptr @malloc(i64 ptrtoint (ptr getelementptr (i1, ptr null, i64 2) to i64))
  %68 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %67, 0
  %69 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %68, ptr %67, 1
  %70 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %69, i64 0, 2
  %71 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %70, i64 2, 3, 0
  %72 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %71, i64 1, 4, 0
  %73 = call ptr @malloc(i64 0)
  %74 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %73, 0
  %75 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %74, ptr %73, 1
  %76 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %75, i64 0, 2
  %77 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %76, i64 0, 3, 0
  %78 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %77, i64 1, 4, 0
  %79 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 0
  %80 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 1
  %81 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 2
  %82 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 3, 0
  %83 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 4, 0
  %84 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 0
  %85 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 1
  %86 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 2
  %87 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 3, 0
  %88 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 4, 0
  %89 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 0
  %90 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 1
  %91 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 2
  %92 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 3, 0
  %93 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 4, 0
  %94 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 0
  %95 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 1
  %96 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 2
  %97 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 3, 0
  %98 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 4, 0
  %99 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 0
  %100 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 1
  %101 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 2
  %102 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 3, 0
  %103 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 4, 0
  call void @dealloc_helper(ptr %79, ptr %80, i64 %81, i64 %82, i64 %83, ptr %84, ptr %85, i64 %86, i64 %87, i64 %88, ptr %89, ptr %90, i64 %91, i64 %92, i64 %93, ptr %94, ptr %95, i64 %96, i64 %97, i64 %98, ptr %99, ptr %100, i64 %101, i64 %102, i64 %103)
  %104 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 1
  %105 = getelementptr i1, ptr %104, i64 0
  %106 = load i1, ptr %105, align 1
  br i1 %106, label %107, label %109

107:                                              ; preds = %0
  %108 = extractvalue { ptr, ptr, i64 } %21, 0
  call void @free(ptr %108)
  br label %109

109:                                              ; preds = %107, %0
  %110 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 1
  %111 = getelementptr i1, ptr %110, i64 1
  %112 = load i1, ptr %111, align 1
  br i1 %112, label %113, label %115

113:                                              ; preds = %109
  %114 = extractvalue { ptr, ptr, i64 } %31, 0
  call void @free(ptr %114)
  br label %115

115:                                              ; preds = %113, %109
  %116 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, 0
  call void @free(ptr %116)
  %117 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, 0
  call void @free(ptr %117)
  %118 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, 0
  call void @free(ptr %118)
  %119 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %72, 0
  call void @free(ptr %119)
  %120 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %78, 0
  call void @free(ptr %120)
  ret i32 %16
}

define i32 @_mlir_ciface_probe() {
  %1 = call i32 @probe()
  ret i32 %1
}

define void @dealloc_helper(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, ptr %5, ptr %6, i64 %7, i64 %8, i64 %9, ptr %10, ptr %11, i64 %12, i64 %13, i64 %14, ptr %15, ptr %16, i64 %17, i64 %18, i64 %19, ptr %20, ptr %21, i64 %22, i64 %23, i64 %24) {
  %26 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %15, 0
  %27 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %26, ptr %16, 1
  %28 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %27, i64 %17, 2
  %29 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %28, i64 %18, 3, 0
  %30 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %29, i64 %19, 4, 0
  %31 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %10, 0
  %32 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %31, ptr %11, 1
  %33 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %32, i64 %12, 2
  %34 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %33, i64 %13, 3, 0
  %35 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %34, i64 %14, 4, 0
  %36 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %20, 0
  %37 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %36, ptr %21, 1
  %38 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %37, i64 %22, 2
  %39 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %38, i64 %23, 3, 0
  %40 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %39, i64 %24, 4, 0
  %41 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %5, 0
  %42 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %41, ptr %6, 1
  %43 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, i64 %7, 2
  %44 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %43, i64 %8, 3, 0
  %45 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %44, i64 %9, 4, 0
  %46 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %0, 0
  %47 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %46, ptr %1, 1
  %48 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %47, i64 %2, 2
  %49 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %48, i64 %3, 3, 0
  %50 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %49, i64 %4, 4, 0
  %51 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %50, 3, 0
  %52 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %45, 3, 0
  br label %53

53:                                               ; preds = %56, %25
  %54 = phi i64 [ %59, %56 ], [ 0, %25 ]
  %55 = icmp slt i64 %54, %52
  br i1 %55, label %56, label %60

56:                                               ; preds = %53
  %57 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %40, 1
  %58 = getelementptr i1, ptr %57, i64 %54
  store i1 false, ptr %58, align 1
  %59 = add i64 %54, 1
  br label %53

60:                                               ; preds = %53
  br label %61

61:                                               ; preds = %103, %60
  %62 = phi i64 [ %107, %103 ], [ 0, %60 ]
  %63 = icmp slt i64 %62, %51
  br i1 %63, label %64, label %108

64:                                               ; preds = %61
  %65 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %50, 1
  %66 = getelementptr i64, ptr %65, i64 %62
  %67 = load i64, ptr %66, align 4
  %68 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %35, 1
  %69 = getelementptr i1, ptr %68, i64 %62
  %70 = load i1, ptr %69, align 1
  br label %71

71:                                               ; preds = %87, %64
  %72 = phi i64 [ %90, %87 ], [ 0, %64 ]
  %73 = phi i1 [ %89, %87 ], [ true, %64 ]
  %74 = icmp slt i64 %72, %52
  br i1 %74, label %75, label %91

75:                                               ; preds = %71
  %76 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %45, 1
  %77 = getelementptr i64, ptr %76, i64 %72
  %78 = load i64, ptr %77, align 4
  %79 = icmp eq i64 %78, %67
  br i1 %79, label %80, label %87

80:                                               ; preds = %75
  %81 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %40, 1
  %82 = getelementptr i1, ptr %81, i64 %72
  %83 = load i1, ptr %82, align 1
  %84 = or i1 %83, %70
  %85 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %40, 1
  %86 = getelementptr i1, ptr %85, i64 %72
  store i1 %84, ptr %86, align 1
  br label %87

87:                                               ; preds = %80, %75
  %88 = icmp ne i64 %78, %67
  %89 = and i1 %73, %88
  %90 = add i64 %72, 1
  br label %71

91:                                               ; preds = %71
  br label %92

92:                                               ; preds = %96, %91
  %93 = phi i64 [ %102, %96 ], [ 0, %91 ]
  %94 = phi i1 [ %101, %96 ], [ %73, %91 ]
  %95 = icmp slt i64 %93, %62
  br i1 %95, label %96, label %103

96:                                               ; preds = %92
  %97 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %50, 1
  %98 = getelementptr i64, ptr %97, i64 %93
  %99 = load i64, ptr %98, align 4
  %100 = icmp ne i64 %99, %67
  %101 = and i1 %94, %100
  %102 = add i64 %93, 1
  br label %92

103:                                              ; preds = %92
  %104 = and i1 %94, %70
  %105 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 1
  %106 = getelementptr i1, ptr %105, i64 %62
  store i1 %104, ptr %106, align 1
  %107 = add i64 %62, 1
  br label %61

108:                                              ; preds = %61
  ret void
}

define void @_mlir_ciface_dealloc_helper(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4) {
  %6 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %0, align 8
  %7 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, 0
  %8 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, 1
  %9 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, 2
  %10 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, 3, 0
  %11 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, 4, 0
  %12 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %1, align 8
  %13 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 0
  %14 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 1
  %15 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 2
  %16 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 3, 0
  %17 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 4, 0
  %18 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %2, align 8
  %19 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, 0
  %20 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, 1
  %21 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, 2
  %22 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, 3, 0
  %23 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, 4, 0
  %24 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %3, align 8
  %25 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %24, 0
  %26 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %24, 1
  %27 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %24, 2
  %28 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %24, 3, 0
  %29 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %24, 4, 0
  %30 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %4, align 8
  %31 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 0
  %32 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 1
  %33 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 2
  %34 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 3, 0
  %35 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %30, 4, 0
  call void @dealloc_helper(ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, ptr %13, ptr %14, i64 %15, i64 %16, i64 %17, ptr %19, ptr %20, i64 %21, i64 %22, i64 %23, ptr %25, ptr %26, i64 %27, i64 %28, i64 %29, ptr %31, ptr %32, i64 %33, i64 %34, i64 %35)
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare ptr @llvm.stacksave.p0() #0

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.stackrestore.p0(ptr) #0

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #1

attributes #0 = { nocallback nofree nosync nounwind willreturn }
attributes #1 = { nocallback nofree nounwind willreturn memory(argmem: readwrite) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
