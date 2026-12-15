<script setup>
import { computed, ref } from 'vue'

const step = ref(0)
const early = ref(false)
const A = [[1, 2], [3, 4]]
const B = [[5, 6], [7, 8]]

// One hop per tick. Only the launch time of A's second row can change.
function trace(i, j) {
  let sum = 0
  let hasError = false
  for (let time = 0; time <= step.value; time++) {
    const ka = time - j - (early.value ? 0 : i)
    const kb = time - i - j
    const a = A[i][ka]
    const b = B[kb]?.[j]
    const pair = a !== undefined && b !== undefined
    const previous = sum
    if (pair) sum += a * b
    if (pair && ka !== kb) hasError = true
    if (time !== step.value) continue
    const inputs = [
      a === undefined ? '无 A' : 'A[' + i + ',' + ka + ']',
      b === undefined ? '无 B' : 'B[' + kb + ',' + j + ']',
    ]
    let status = kb < 0 ? '还未开始' : '已完成'
    if (pair) status = ka === kb ? 'k = ' + ka : '错配 · k 不同'
    else if (hasError) status = '保留了错项'
    else if (a !== undefined || b !== undefined) status = '只到一项'
    return {
      i, j, status, pair, hasError,
      inputs: inputs.join('  '),
      expression: pair ? previous + ' + ' + a + '×' + b + ' = ' + sum
                       : (a ?? '—') + ' × ' + (b ?? '—') + '　和 ' + sum
    }
  }
}
const cells = computed(() => [trace(0, 0), trace(0, 1), trace(1, 0), trace(1, 1)])
const normalNotes = [
  '只有左上角收到一对数。1 下一拍向右走，5 向下走。',
  '左下角收到 3 和 5，两项的 k 都是 0。右下角还要等一拍。',
  '右下角收到 3 和 6，左下角用 4 和 7 完成第二次累加。',
  '右下角也算完了。读出四个部分和，就得到了整个结果。'
]
const earlyNotes = [
  '3 提前到达左下角。5 还在左上角，3 直接向右传。',
  '左下角把 4 和 5 相乘。A 的 k 是 1，B 的 k 却是 0。',
  '左下角的 7 等不到 4。右下角也配错了，4 遇到了 6。',
  '右下角只剩下 8 到达。下排留下 20 和 24，两个结果都错了。'
]
</script>

<template>
  <div class="array-steps" role="group" aria-label="2×2 输出驻留阵列">
    <div class="steps" role="group" aria-label="选择时刻">
      <button v-for="t in [0,1,2,3]" :key="t" type="button"
              :aria-pressed="step === t" @click="step = t">t = {{ t }}</button>
    </div>
    <label>
      <input type="checkbox" v-model="early">
      让 A 的第二行提前一拍
    </label>
    <div aria-live="polite" aria-atomic="true">
      <div class="grid">
        <div v-for="cell in cells" :key="2 * cell.i + cell.j" class="pe"
             :class="{ active: cell.pair, wrong: cell.hasError }">
          <strong>PE[{{ cell.i }},{{ cell.j }}]</strong>
          <span class="inputs">{{ cell.inputs }}</span>
          <b>{{ cell.expression }}</b>
          <span class="state">{{ cell.status }}</span>
        </div>
      </div>
      <div class="note">{{ (early ? earlyNotes : normalNotes)[step] }}</div>
    </div>
  </div>
</template>

<style scoped>
.array-steps {
  max-width: 530px;
  margin: 22px auto;
  padding: 12px;
  border-radius: 12px;
  border: 1px solid var(--vp-c-divider);
  color: var(--vp-c-text-1);
  background: var(--vp-c-bg-alt);
  font-size: 15px;
  line-height: 1.6;
}
.steps, .grid { display: grid; gap: 8px; }
.steps { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.steps button {
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 7px;
  min-height: 42px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.steps button[aria-pressed=true] { color: white; background: #285c98; border-color: #285c98; }
.steps button:focus-visible, input:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
label { display: flex; align-items: center; gap: 8px; min-height: 46px; cursor: pointer; }
input { width: 18px; height: 18px; appearance: auto; accent-color: #285c98; }
.grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.pe {
  background: var(--vp-c-bg);
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 8px 2px;
  color: var(--vp-c-text-2);
  border-radius: 9px;
  border: 1px solid var(--vp-c-divider);
}
.active { background: var(--vp-c-tip-soft); color: var(--vp-c-tip-1); border-color: currentColor; }
.wrong { background: var(--vp-c-danger-soft); color: var(--vp-c-danger-1); border-color: currentColor; }
.inputs { font-size: 14px; white-space: pre-wrap; font-variant-numeric: tabular-nums; }
.pe b { color: var(--vp-c-text-1); font-size: 18px; margin: 5px 0; }
.state { font-size: 14px; }
.note { margin: 12px 3px 0; min-height: 3.2em; }
@media (max-width: 480px) {
  .array-steps { padding: 8px; font-size: 14px; }
  .inputs, .state { font-size: 13px; }
  .pe b { font-size: 16px; }
  .note { min-height: 4.8em; }
}
</style>
