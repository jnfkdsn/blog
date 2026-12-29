; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

@literal_3 = private constant float 2.000000e+00

define void @mt_compute(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %14, ptr %15, i64 %16, ptr %17, ptr %18, i64 %19, i64 %20, i64 %21, i64 %22, i64 %23, ptr %24, ptr %25, i64 %26, i64 %27, i64 %28, i64 %29, i64 %30, ptr %31, ptr %32, i64 %33, i64 %34, i64 %35, i64 %36, i64 %37, ptr %38, ptr %39, i64 %40, i64 %41, i64 %42, i64 %43, i64 %44, ptr %45, ptr %46, i64 %47, i64 %48, i64 %49, i64 %50, i64 %51, ptr %52, ptr %53, i64 %54, i64 %55, i64 %56, i64 %57, i64 %58) {
  %60 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %52, 0
  %61 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %60, ptr %53, 1
  %62 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %61, i64 %54, 2
  %63 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, i64 %55, 3, 0
  %64 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %63, i64 %57, 4, 0
  %65 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %64, i64 %56, 3, 1
  %66 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %65, i64 %58, 4, 1
  %67 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %45, 0
  %68 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %67, ptr %46, 1
  %69 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %68, i64 %47, 2
  %70 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %69, i64 %48, 3, 0
  %71 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, i64 %50, 4, 0
  %72 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %71, i64 %49, 3, 1
  %73 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %72, i64 %51, 4, 1
  %74 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %38, 0
  %75 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %74, ptr %39, 1
  %76 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %75, i64 %40, 2
  %77 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %76, i64 %41, 3, 0
  %78 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %77, i64 %43, 4, 0
  %79 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %78, i64 %42, 3, 1
  %80 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %79, i64 %44, 4, 1
  %81 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %31, 0
  %82 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %81, ptr %32, 1
  %83 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %82, i64 %33, 2
  %84 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %83, i64 %34, 3, 0
  %85 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %84, i64 %36, 4, 0
  %86 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %85, i64 %35, 3, 1
  %87 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %86, i64 %37, 4, 1
  %88 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %24, 0
  %89 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %88, ptr %25, 1
  %90 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %89, i64 %26, 2
  %91 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %90, i64 %27, 3, 0
  %92 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %91, i64 %29, 4, 0
  %93 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %92, i64 %28, 3, 1
  %94 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %93, i64 %30, 4, 1
  %95 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %17, 0
  %96 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %95, ptr %18, 1
  %97 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %96, i64 %19, 2
  %98 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %97, i64 %20, 3, 0
  %99 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %98, i64 %22, 4, 0
  %100 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %99, i64 %21, 3, 1
  %101 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %100, i64 %23, 4, 1
  %102 = insertvalue { ptr, ptr, i64 } undef, ptr %14, 0
  %103 = insertvalue { ptr, ptr, i64 } %102, ptr %15, 1
  %104 = insertvalue { ptr, ptr, i64 } %103, i64 %16, 2
  %105 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %7, 0
  %106 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %105, ptr %8, 1
  %107 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %106, i64 %9, 2
  %108 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %107, i64 %10, 3, 0
  %109 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %108, i64 %12, 4, 0
  %110 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %109, i64 %11, 3, 1
  %111 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %110, i64 %13, 4, 1
  %112 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %0, 0
  %113 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %112, ptr %1, 1
  %114 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %113, i64 %2, 2
  %115 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %114, i64 %3, 3, 0
  %116 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %115, i64 %5, 4, 0
  %117 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %116, i64 %4, 3, 1
  %118 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %117, i64 %6, 4, 1
  br label %119

119:                                              ; preds = %144, %59
  %120 = phi i64 [ %145, %144 ], [ 0, %59 ]
  %121 = icmp slt i64 %120, 2
  br i1 %121, label %122, label %146

122:                                              ; preds = %119
  br label %123

123:                                              ; preds = %139, %122
  %124 = phi i64 [ %143, %139 ], [ 0, %122 ]
  %125 = icmp slt i64 %124, 1
  br i1 %125, label %126, label %144

126:                                              ; preds = %123
  br label %127

127:                                              ; preds = %131, %126
  %128 = phi i64 [ %138, %131 ], [ 0, %126 ]
  %129 = phi float [ %137, %131 ], [ 0.000000e+00, %126 ]
  %130 = icmp slt i64 %128, 2
  br i1 %130, label %131, label %139

131:                                              ; preds = %127
  %132 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %118, 1
  %133 = mul i64 %120, 2
  %134 = add i64 %133, %128
  %135 = getelementptr float, ptr %132, i64 %134
  %136 = load float, ptr %135, align 4
  %137 = fadd float %129, %136
  %138 = add i64 %128, 1
  br label %127

139:                                              ; preds = %127
  %140 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %111, 1
  %141 = add i64 %120, %124
  %142 = getelementptr float, ptr %140, i64 %141
  store float %129, ptr %142, align 4
  %143 = add i64 %124, 1
  br label %123

144:                                              ; preds = %123
  %145 = add i64 %120, 1
  br label %119

146:                                              ; preds = %119
  %147 = load float, ptr @literal_3, align 4
  %148 = extractvalue { ptr, ptr, i64 } %104, 1
  store float %147, ptr %148, align 4
  br label %149

149:                                              ; preds = %163, %146
  %150 = phi i64 [ %164, %163 ], [ 0, %146 ]
  %151 = icmp slt i64 %150, 2
  br i1 %151, label %152, label %165

152:                                              ; preds = %149
  br label %153

153:                                              ; preds = %156, %152
  %154 = phi i64 [ %162, %156 ], [ 0, %152 ]
  %155 = icmp slt i64 %154, 1
  br i1 %155, label %156, label %163

156:                                              ; preds = %153
  %157 = extractvalue { ptr, ptr, i64 } %104, 1
  %158 = load float, ptr %157, align 4
  %159 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %101, 1
  %160 = add i64 %150, %154
  %161 = getelementptr float, ptr %159, i64 %160
  store float %158, ptr %161, align 4
  %162 = add i64 %154, 1
  br label %153

163:                                              ; preds = %153
  %164 = add i64 %150, 1
  br label %149

165:                                              ; preds = %149
  br label %166

166:                                              ; preds = %187, %165
  %167 = phi i64 [ %188, %187 ], [ 0, %165 ]
  %168 = icmp slt i64 %167, 2
  br i1 %168, label %169, label %189

169:                                              ; preds = %166
  br label %170

170:                                              ; preds = %173, %169
  %171 = phi i64 [ %186, %173 ], [ 0, %169 ]
  %172 = icmp slt i64 %171, 1
  br i1 %172, label %173, label %187

173:                                              ; preds = %170
  %174 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %111, 1
  %175 = add i64 %167, %171
  %176 = getelementptr float, ptr %174, i64 %175
  %177 = load float, ptr %176, align 4
  %178 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %101, 1
  %179 = add i64 %167, %171
  %180 = getelementptr float, ptr %178, i64 %179
  %181 = load float, ptr %180, align 4
  %182 = fdiv float %177, %181
  %183 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %94, 1
  %184 = add i64 %167, %171
  %185 = getelementptr float, ptr %183, i64 %184
  store float %182, ptr %185, align 4
  %186 = add i64 %171, 1
  br label %170

187:                                              ; preds = %170
  %188 = add i64 %167, 1
  br label %166

189:                                              ; preds = %166
  br label %190

190:                                              ; preds = %207, %189
  %191 = phi i64 [ %208, %207 ], [ 0, %189 ]
  %192 = icmp slt i64 %191, 2
  br i1 %192, label %193, label %209

193:                                              ; preds = %190
  br label %194

194:                                              ; preds = %197, %193
  %195 = phi i64 [ %206, %197 ], [ 0, %193 ]
  %196 = icmp slt i64 %195, 2
  br i1 %196, label %197, label %207

197:                                              ; preds = %194
  %198 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %94, 1
  %199 = add i64 %191, 0
  %200 = getelementptr float, ptr %198, i64 %199
  %201 = load float, ptr %200, align 4
  %202 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %87, 1
  %203 = mul i64 %191, 2
  %204 = add i64 %203, %195
  %205 = getelementptr float, ptr %202, i64 %204
  store float %201, ptr %205, align 4
  %206 = add i64 %195, 1
  br label %194

207:                                              ; preds = %194
  %208 = add i64 %191, 1
  br label %190

209:                                              ; preds = %190
  br label %210

210:                                              ; preds = %234, %209
  %211 = phi i64 [ %235, %234 ], [ 0, %209 ]
  %212 = icmp slt i64 %211, 2
  br i1 %212, label %213, label %236

213:                                              ; preds = %210
  br label %214

214:                                              ; preds = %217, %213
  %215 = phi i64 [ %233, %217 ], [ 0, %213 ]
  %216 = icmp slt i64 %215, 2
  br i1 %216, label %217, label %234

217:                                              ; preds = %214
  %218 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %118, 1
  %219 = mul i64 %211, 2
  %220 = add i64 %219, %215
  %221 = getelementptr float, ptr %218, i64 %220
  %222 = load float, ptr %221, align 4
  %223 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %87, 1
  %224 = mul i64 %211, 2
  %225 = add i64 %224, %215
  %226 = getelementptr float, ptr %223, i64 %225
  %227 = load float, ptr %226, align 4
  %228 = fsub float %222, %227
  %229 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %80, 1
  %230 = mul i64 %211, 2
  %231 = add i64 %230, %215
  %232 = getelementptr float, ptr %229, i64 %231
  store float %228, ptr %232, align 4
  %233 = add i64 %215, 1
  br label %214

234:                                              ; preds = %214
  %235 = add i64 %211, 1
  br label %210

236:                                              ; preds = %210
  br label %237

237:                                              ; preds = %255, %236
  %238 = phi i64 [ %256, %255 ], [ 0, %236 ]
  %239 = icmp slt i64 %238, 2
  br i1 %239, label %240, label %257

240:                                              ; preds = %237
  br label %241

241:                                              ; preds = %244, %240
  %242 = phi i64 [ %254, %244 ], [ 0, %240 ]
  %243 = icmp slt i64 %242, 2
  br i1 %243, label %244, label %255

244:                                              ; preds = %241
  %245 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %80, 1
  %246 = mul i64 %238, 2
  %247 = add i64 %246, %242
  %248 = getelementptr float, ptr %245, i64 %247
  %249 = load float, ptr %248, align 4
  %250 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %73, 1
  %251 = mul i64 %238, 2
  %252 = add i64 %251, %242
  %253 = getelementptr float, ptr %250, i64 %252
  store float %249, ptr %253, align 4
  %254 = add i64 %242, 1
  br label %241

255:                                              ; preds = %241
  %256 = add i64 %238, 1
  br label %237

257:                                              ; preds = %237
  br label %258

258:                                              ; preds = %274, %257
  %259 = phi i64 [ %275, %274 ], [ 0, %257 ]
  %260 = icmp slt i64 %259, 2
  br i1 %260, label %261, label %276

261:                                              ; preds = %258
  br label %262

262:                                              ; preds = %265, %261
  %263 = phi i64 [ %273, %265 ], [ 0, %261 ]
  %264 = icmp slt i64 %263, 1
  br i1 %264, label %265, label %274

265:                                              ; preds = %262
  %266 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %94, 1
  %267 = add i64 %259, %263
  %268 = getelementptr float, ptr %266, i64 %267
  %269 = load float, ptr %268, align 4
  %270 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %66, 1
  %271 = add i64 %259, %263
  %272 = getelementptr float, ptr %270, i64 %271
  store float %269, ptr %272, align 4
  %273 = add i64 %263, 1
  br label %262

274:                                              ; preds = %262
  %275 = add i64 %259, 1
  br label %258

276:                                              ; preds = %258
  ret void
}

define void @_mlir_ciface_mt_compute(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7, ptr %8) {
  %10 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %0, align 8
  %11 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 0
  %12 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 1
  %13 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 2
  %14 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 3, 0
  %15 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 3, 1
  %16 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 4, 0
  %17 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 4, 1
  %18 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %1, align 8
  %19 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 0
  %20 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 1
  %21 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 2
  %22 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 3, 0
  %23 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 3, 1
  %24 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 4, 0
  %25 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, 4, 1
  %26 = load { ptr, ptr, i64 }, ptr %2, align 8
  %27 = extractvalue { ptr, ptr, i64 } %26, 0
  %28 = extractvalue { ptr, ptr, i64 } %26, 1
  %29 = extractvalue { ptr, ptr, i64 } %26, 2
  %30 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %3, align 8
  %31 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 0
  %32 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 1
  %33 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 2
  %34 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 3, 0
  %35 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 3, 1
  %36 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 4, 0
  %37 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, 4, 1
  %38 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %4, align 8
  %39 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 0
  %40 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 1
  %41 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 2
  %42 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 0
  %43 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 3, 1
  %44 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 0
  %45 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %38, 4, 1
  %46 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %5, align 8
  %47 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 0
  %48 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 1
  %49 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 2
  %50 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 3, 0
  %51 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 3, 1
  %52 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 4, 0
  %53 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %46, 4, 1
  %54 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %6, align 8
  %55 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 0
  %56 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 1
  %57 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 2
  %58 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 3, 0
  %59 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 3, 1
  %60 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 4, 0
  %61 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %54, 4, 1
  %62 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %7, align 8
  %63 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 0
  %64 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 1
  %65 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 2
  %66 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 3, 0
  %67 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 3, 1
  %68 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 4, 0
  %69 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %62, 4, 1
  %70 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %8, align 8
  %71 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 0
  %72 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 1
  %73 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 2
  %74 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 3, 0
  %75 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 3, 1
  %76 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 4, 0
  %77 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %70, 4, 1
  call void @mt_compute(ptr %11, ptr %12, i64 %13, i64 %14, i64 %15, i64 %16, i64 %17, ptr %19, ptr %20, i64 %21, i64 %22, i64 %23, i64 %24, i64 %25, ptr %27, ptr %28, i64 %29, ptr %31, ptr %32, i64 %33, i64 %34, i64 %35, i64 %36, i64 %37, ptr %39, ptr %40, i64 %41, i64 %42, i64 %43, i64 %44, i64 %45, ptr %47, ptr %48, i64 %49, i64 %50, i64 %51, i64 %52, i64 %53, ptr %55, ptr %56, i64 %57, i64 %58, i64 %59, i64 %60, i64 %61, ptr %63, ptr %64, i64 %65, i64 %66, i64 %67, i64 %68, i64 %69, ptr %71, ptr %72, i64 %73, i64 %74, i64 %75, i64 %76, i64 %77)
  ret void
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
