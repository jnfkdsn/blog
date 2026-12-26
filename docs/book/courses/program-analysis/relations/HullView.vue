<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

type Point = [number, number]
const choices = ['独立区间', '差分约束', '八边形', '仿射包', '凸包']
const kind = ref(2)
const third = ref(false)
const A: Point = [3, 0], B: Point = [0, 2], C: Point = [0, 0]
const columns = [-1, 0, 1, 2, 3, 4, 5, 6], lines = [-2, -1, 0, 1, 2, 3]
const X = (x: number) => 62 + 42 * x
const Y = (y: number) => 148 - 42 * y
const polygon = computed<Point[]>(() => {
  switch (kind.value) {
    case 0:
    case 1: return [C, A, [3, 2], B]
    case 2: return [third.value ? C : [2, 0], A, [1, 2], B]
    case 4: return third.value ? [C, A, B] : []
    default: return []
  }
})
const explanation = computed(() => {
  switch (kind.value) {
    case 0: return '0 ≤ x ≤ 3，0 ≤ y ≤ 2。两轴的端点都由 A、B 取到。'
    case 1: return '−2 ≤ x − y ≤ 3。两个极值就在 B 和 A，矩形内没有点会违反这对界。'
    case 2: return third.value ? '0 ≤ x + y ≤ 3。C 使左下角重新进入范围，右上角仍被切去。'
                              : '2 ≤ x + y ≤ 3。两条斜线各切去一个角，留下四边形。'
    case 3: return third.value ? '三个点不共线。仿射包覆盖整个平面，图框没有边界约束的含义。'
                              : '2x + 3y = 6。直线向两端无限延伸，坐标可以为负。'
    default: return third.value ? 'x、y 非负且 2x + 3y ≤ 6。三角形的三条边也包含在内。'
                               : '2x + 3y = 6，且 x、y 非负。只保留直线在 A、B 之间的线段，含两个端点。'
  }
})
function contains(x: number, y: number) {
  const box = x >= 0 && y >= 0 && x <= 3 && y <= 2
  switch (kind.value) {
    case 0: return box
    case 1: return box && x-y >= -2 && x-y <= 3
    case 2: return box && x+y <= 3 && x+y >= (third.value ? 0 : 2)
    case 3: return third.value || 2*x+3*y === 6
    default: return x >= 0 && y >= 0 && (third.value ? 2*x+3*y <= 6 : 2*x+3*y === 6)
  }
}
const samples = computed(() => third.value ? [A, B, C] : [A, B])
</script>

<template>
  <StudyFigure label="同一组点在五种表示下的最小覆盖">
    <div class="controls" role="group" aria-label="参与合流的点">
      <button :aria-pressed="!third" @click="third = false">只有 A、B</button>
      <button :aria-pressed="third" @click="third = true">加入 C</button>
    </div>
    <div class="controls modes" role="group" aria-label="关系域">
      <button v-for="(name, i) in choices" :key="name" :aria-pressed="kind === i" @click="kind = i">{{ name }}</button>
    </div>
    <div class="sheet">
      <svg viewBox="0 0 360 268" role="img" :aria-label="choices[kind] + '。' + explanation">
        <g class="grid-lines">
          <line v-for="x in columns" :key="'x'+x" :x1="X(x)" :x2="X(x)" y1="0" y2="268" />
          <line v-for="y in lines" :key="'y'+y" :y1="Y(y)" :y2="Y(y)" x1="0" x2="360" />
        </g>
        <g class="axes">
          <path d="M 3 148 H 354 l -7 -4 m 7 4 l -7 4 M 62 264 V 5 l -4 7 m 4 -7 l 4 7"/>
          <text v-for="x in columns" :key="'t'+x" :x="x === 0 ? 46 : X(x)" y="170">{{ x }}</text>
          <text v-for="y in lines.filter(n => n !== 0)" :key="'u'+y" x="45" :y="Y(y)+5">{{ y }}</text>
          <text x="350" y="136">x</text><text x="78" y="15">y</text>
        </g>
        <polygon v-if="polygon.length" class="region"
          :points="polygon.map(([x,y]) => X(x) + ',' + Y(y)).join(' ')" />
        <rect v-else-if="third" width="360" height="268" fill="var(--wash)" />
        <line v-else class="region" :x1="X(kind === 3 ? -3 : 0)" :y1="Y(kind === 3 ? 4 : 2)"
          :x2="X(kind === 3 ? 9 : 3)" :y2="Y(kind === 3 ? -4 : 0)" />
        <g v-for="x in columns" :key="'column'+x">
          <circle v-for="y in lines.filter(n => contains(x,n))" :key="y"
            :cx="X(x)" :cy="Y(y)" r="2.8" fill="var(--ink)" />
        </g>
        <g v-for="([x,y], i) in samples" :key="i" class="sample">
          <circle :cx="X(x)" :cy="Y(y)" r="6"/>
          <text :x="X(x)+13" :y="Y(y)-10">{{ 'ABC'[i] }}</text>
        </g>
        <g class="probe">
          <circle :cx="X(2)" :cy="Y(1)" r="7"/>
          <circle :cx="X(6)" :cy="Y(-2)" r="7"/>
          <text :x="X(2)+15" :y="Y(1)-10">D</text>
          <text :x="X(6)+15" :y="Y(-2)-10">E</text>
        </g>
      </svg>
      <div class="hint">大实点是输入。小实点是覆盖内的其他整数点。空圈标出两个待检查的位置。</div>
    </div>
    <div aria-live="polite">
      <div class="probes">
        <span>D (2, 1)　<b>{{ contains(2,1) ? '保留' : '排除' }}</b></span>
        <span>E (6, −2)　<b>{{ contains(6,-2) ? '保留' : '排除' }}</b></span>
      </div>
      <div><b class="value">{{ choices[kind] }}</b>　{{ explanation }}</div>
    </div>
  </StudyFigure>
</template>

<style scoped>
svg {display:block;width:100%;max-width:470px;overflow:hidden;margin:0 auto}
svg text {text-anchor:middle;fill:currentColor;font-size:16px}
.grid-lines {stroke:var(--line);stroke-width:1}
.axes {color:var(--muted)}
.axes path {fill:none;stroke:currentColor;stroke-width:1.4}
.region {fill:var(--wash);stroke:var(--ink);stroke-width:2.6}
.sample {fill:var(--ink);color:var(--ink);font-weight:700}
.probe {color:var(--accent);font-weight:700}
.probe circle {fill:none;stroke:currentColor;stroke-width:2.4}
.probes {display:flex;flex-wrap:wrap;gap:5px 20px;margin:12px 0 7px}
.probes b {color:var(--ink)}
.controls.modes {margin-top:-3px}
@media(max-width:400px) { .probes {gap:4px 12px} svg text {font-size:17px} }
</style>
