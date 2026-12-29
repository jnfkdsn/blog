; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define void @mt_compute(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %14, ptr %15, i64 %16, i64 %17, i64 %18, ptr %19, ptr %20, i64 %21, i64 %22, i64 %23, i64 %24, i64 %25, ptr %26, ptr %27, i64 %28, i64 %29, i64 %30, i64 %31, i64 %32, ptr %33, ptr %34, i64 %35, i64 %36, i64 %37, i64 %38, i64 %39, ptr %40, ptr %41, i64 %42, i64 %43, i64 %44, i64 %45, i64 %46, ptr %47, ptr %48, i64 %49, i64 %50, i64 %51, i64 %52, i64 %53) {
  %55 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %47, 0
  %56 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, ptr %48, 1
  %57 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %56, i64 %49, 2
  %58 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %57, i64 %50, 3, 0
  %59 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %58, i64 %52, 4, 0
  %60 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %59, i64 %51, 3, 1
  %61 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %60, i64 %53, 4, 1
  %62 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %40, 0
  %63 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, ptr %41, 1
  %64 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, i64 %42, 2
  %65 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %64, i64 %43, 3, 0
  %66 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %65, i64 %45, 4, 0
  %67 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %66, i64 %44, 3, 1
  %68 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %67, i64 %46, 4, 1
  %69 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %33, 0
  %70 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %69, ptr %34, 1
  %71 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, i64 %35, 2
  %72 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %71, i64 %36, 3, 0
  %73 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %72, i64 %38, 4, 0
  %74 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %73, i64 %37, 3, 1
  %75 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %74, i64 %39, 4, 1
  %76 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %26, 0
  %77 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %76, ptr %27, 1
  %78 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %77, i64 %28, 2
  %79 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %78, i64 %29, 3, 0
  %80 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %79, i64 %31, 4, 0
  %81 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %80, i64 %30, 3, 1
  %82 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %81, i64 %32, 4, 1
  %83 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %19, 0
  %84 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %83, ptr %20, 1
  %85 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, i64 %21, 2
  %86 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %85, i64 %22, 3, 0
  %87 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %86, i64 %24, 4, 0
  %88 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %87, i64 %23, 3, 1
  %89 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %88, i64 %25, 4, 1
  %90 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %14, 0
  %91 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %90, ptr %15, 1
  %92 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %91, i64 %16, 2
  %93 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %92, i64 %17, 3, 0
  %94 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %93, i64 %18, 4, 0
  %95 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %7, 0
  %96 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %95, ptr %8, 1
  %97 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %96, i64 %9, 2
  %98 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %97, i64 %10, 3, 0
  %99 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %98, i64 %12, 4, 0
  %100 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %99, i64 %11, 3, 1
  %101 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %100, i64 %13, 4, 1
  %102 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %0, 0
  %103 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %102, ptr %1, 1
  %104 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %103, i64 %2, 2
  %105 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %104, i64 %3, 3, 0
  %106 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %105, i64 %5, 4, 0
  %107 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %106, i64 %4, 3, 1
  %108 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %107, i64 %6, 4, 1
  br label %109

109:                                              ; preds = %141, %54
  %110 = phi i64 [ %142, %141 ], [ 0, %54 ]
  %111 = icmp slt i64 %110, 2
  br i1 %111, label %112, label %143

112:                                              ; preds = %109
  br label %113

113:                                              ; preds = %135, %112
  %114 = phi i64 [ %140, %135 ], [ 0, %112 ]
  %115 = icmp slt i64 %114, 2
  br i1 %115, label %116, label %141

116:                                              ; preds = %113
  br label %117

117:                                              ; preds = %121, %116
  %118 = phi i64 [ %134, %121 ], [ 0, %116 ]
  %119 = phi float [ %133, %121 ], [ 0.000000e+00, %116 ]
  %120 = icmp slt i64 %118, 3
  br i1 %120, label %121, label %135

121:                                              ; preds = %117
  %122 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %108, 1
  %123 = mul i64 %110, 3
  %124 = add i64 %123, %118
  %125 = getelementptr float, ptr %122, i64 %124
  %126 = load float, ptr %125, align 4
  %127 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %101, 1
  %128 = mul i64 %118, 2
  %129 = add i64 %128, %114
  %130 = getelementptr float, ptr %127, i64 %129
  %131 = load float, ptr %130, align 4
  %132 = fmul float %126, %131
  %133 = fadd float %119, %132
  %134 = add i64 %118, 1
  br label %117

135:                                              ; preds = %117
  %136 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %89, 1
  %137 = mul i64 %110, 2
  %138 = add i64 %137, %114
  %139 = getelementptr float, ptr %136, i64 %138
  store float %119, ptr %139, align 4
  %140 = add i64 %114, 1
  br label %113

141:                                              ; preds = %113
  %142 = add i64 %110, 1
  br label %109

143:                                              ; preds = %109
  br label %144

144:                                              ; preds = %166, %143
  %145 = phi i64 [ %167, %166 ], [ 0, %143 ]
  %146 = icmp slt i64 %145, 2
  br i1 %146, label %147, label %168

147:                                              ; preds = %144
  br label %148

148:                                              ; preds = %151, %147
  %149 = phi i64 [ %165, %151 ], [ 0, %147 ]
  %150 = icmp slt i64 %149, 2
  br i1 %150, label %151, label %166

151:                                              ; preds = %148
  %152 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %89, 1
  %153 = mul i64 %145, 2
  %154 = add i64 %153, %149
  %155 = getelementptr float, ptr %152, i64 %154
  %156 = load float, ptr %155, align 4
  %157 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %94, 1
  %158 = getelementptr float, ptr %157, i64 %149
  %159 = load float, ptr %158, align 4
  %160 = fadd float %156, %159
  %161 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %82, 1
  %162 = mul i64 %145, 2
  %163 = add i64 %162, %149
  %164 = getelementptr float, ptr %161, i64 %163
  store float %160, ptr %164, align 4
  %165 = add i64 %149, 1
  br label %148

166:                                              ; preds = %148
  %167 = add i64 %145, 1
  br label %144

168:                                              ; preds = %144
  br label %169

169:                                              ; preds = %189, %168
  %170 = phi i64 [ %190, %189 ], [ 0, %168 ]
  %171 = icmp slt i64 %170, 2
  br i1 %171, label %172, label %191

172:                                              ; preds = %169
  br label %173

173:                                              ; preds = %176, %172
  %174 = phi i64 [ %188, %176 ], [ 0, %172 ]
  %175 = icmp slt i64 %174, 2
  br i1 %175, label %176, label %189

176:                                              ; preds = %173
  %177 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %82, 1
  %178 = mul i64 %170, 2
  %179 = add i64 %178, %174
  %180 = getelementptr float, ptr %177, i64 %179
  %181 = load float, ptr %180, align 4
  %182 = fcmp olt float %181, 0.000000e+00
  %183 = select i1 %182, float 0.000000e+00, float %181
  %184 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %75, 1
  %185 = mul i64 %170, 2
  %186 = add i64 %185, %174
  %187 = getelementptr float, ptr %184, i64 %186
  store float %183, ptr %187, align 4
  %188 = add i64 %174, 1
  br label %173

189:                                              ; preds = %173
  %190 = add i64 %170, 1
  br label %169

191:                                              ; preds = %169
  br label %192

192:                                              ; preds = %210, %191
  %193 = phi i64 [ %211, %210 ], [ 0, %191 ]
  %194 = icmp slt i64 %193, 2
  br i1 %194, label %195, label %212

195:                                              ; preds = %192
  br label %196

196:                                              ; preds = %199, %195
  %197 = phi i64 [ %209, %199 ], [ 0, %195 ]
  %198 = icmp slt i64 %197, 2
  br i1 %198, label %199, label %210

199:                                              ; preds = %196
  %200 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %89, 1
  %201 = mul i64 %193, 2
  %202 = add i64 %201, %197
  %203 = getelementptr float, ptr %200, i64 %202
  %204 = load float, ptr %203, align 4
  %205 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %68, 1
  %206 = mul i64 %193, 2
  %207 = add i64 %206, %197
  %208 = getelementptr float, ptr %205, i64 %207
  store float %204, ptr %208, align 4
  %209 = add i64 %197, 1
  br label %196

210:                                              ; preds = %196
  %211 = add i64 %193, 1
  br label %192

212:                                              ; preds = %192
  br label %213

213:                                              ; preds = %231, %212
  %214 = phi i64 [ %232, %231 ], [ 0, %212 ]
  %215 = icmp slt i64 %214, 2
  br i1 %215, label %216, label %233

216:                                              ; preds = %213
  br label %217

217:                                              ; preds = %220, %216
  %218 = phi i64 [ %230, %220 ], [ 0, %216 ]
  %219 = icmp slt i64 %218, 2
  br i1 %219, label %220, label %231

220:                                              ; preds = %217
  %221 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %75, 1
  %222 = mul i64 %214, 2
  %223 = add i64 %222, %218
  %224 = getelementptr float, ptr %221, i64 %223
  %225 = load float, ptr %224, align 4
  %226 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %61, 1
  %227 = mul i64 %214, 2
  %228 = add i64 %227, %218
  %229 = getelementptr float, ptr %226, i64 %228
  store float %225, ptr %229, align 4
  %230 = add i64 %218, 1
  br label %217

231:                                              ; preds = %217
  %232 = add i64 %214, 1
  br label %213

233:                                              ; preds = %213
  ret void
}

define void @_mlir_ciface_mt_compute(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7) {
  %9 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %0, align 8
  %10 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 0
  %11 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 1
  %12 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 2
  %13 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 3, 0
  %14 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 3, 1
  %15 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 4, 0
  %16 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, 4, 1
  %17 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %1, align 8
  %18 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 0
  %19 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 1
  %20 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 2
  %21 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 3, 0
  %22 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 3, 1
  %23 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 4, 0
  %24 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 4, 1
  %25 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %2, align 8
  %26 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %25, 0
  %27 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %25, 1
  %28 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %25, 2
  %29 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %25, 3, 0
  %30 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %25, 4, 0
  %31 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %3, align 8
  %32 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 0
  %33 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 1
  %34 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 2
  %35 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 3, 0
  %36 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 3, 1
  %37 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 4, 0
  %38 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, 4, 1
  %39 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %4, align 8
  %40 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 0
  %41 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 1
  %42 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 2
  %43 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 3, 0
  %44 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 3, 1
  %45 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 4, 0
  %46 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %39, 4, 1
  %47 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %5, align 8
  %48 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 0
  %49 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 1
  %50 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 2
  %51 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 3, 0
  %52 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 3, 1
  %53 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 4, 0
  %54 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %47, 4, 1
  %55 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %6, align 8
  %56 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 0
  %57 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 1
  %58 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 2
  %59 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 3, 0
  %60 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 3, 1
  %61 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 4, 0
  %62 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %55, 4, 1
  %63 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %7, align 8
  %64 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 0
  %65 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 1
  %66 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 2
  %67 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 3, 0
  %68 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 3, 1
  %69 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 4, 0
  %70 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, 4, 1
  call void @mt_compute(ptr %10, ptr %11, i64 %12, i64 %13, i64 %14, i64 %15, i64 %16, ptr %18, ptr %19, i64 %20, i64 %21, i64 %22, i64 %23, i64 %24, ptr %26, ptr %27, i64 %28, i64 %29, i64 %30, ptr %32, ptr %33, i64 %34, i64 %35, i64 %36, i64 %37, i64 %38, ptr %40, ptr %41, i64 %42, i64 %43, i64 %44, i64 %45, i64 %46, ptr %48, ptr %49, i64 %50, i64 %51, i64 %52, i64 %53, i64 %54, ptr %56, ptr %57, i64 %58, i64 %59, i64 %60, i64 %61, i64 %62, ptr %64, ptr %65, i64 %66, i64 %67, i64 %68, i64 %69, i64 %70)
  ret void
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
