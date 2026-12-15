<script setup>
import { computed, ref } from 'vue'

const empty = ref(false)
const old = ref(false)
const i = ref(0)
const data = computed(() => empty.value ? [] : [3, -2, 4])
const done = computed(() => i.value === data.value.length)
const expected = computed(() => data.value.slice(0, i.value).reduce((s, v) => s + Math.max(0, v), 0))
const carried = computed(() => old.value ? 0 : expected.value)
const value = computed(() => data.value[i.value])
const next = computed(() => carried.value + Math.max(0, value.value ?? 0))
function choose(input) {
  empty.value = input
  i.value = 0
}
</script>

<template>
  <figure class="prefix-trace" aria-label="比较前缀和与循环实际携带的数">
    <div class="row">
      <span>输入</span>
      <button type="button" v-for="flag in [false,true]" :key="String(flag)"
        :aria-pressed="empty===flag" @click="choose(flag)">{{ flag ? '空数组' : '[3, −2, 4]' }}</button>
    </div>
    <div class="row mode">
      <span>回传</span>
      <button type="button" v-for="flag in [false,true]" :key="String(flag)"
        :aria-pressed="old===flag" @click="old=flag">{{ flag ? '%s' : '%next' }}</button>
    </div>
    <div aria-live="polite">
      <div class="row steps">
        <button type="button" v-for="k in data.length+1" :key="k" :aria-pressed="i===k-1"
          @click="i=k-1">{{ k===data.length+1 ? '退出' : 'i = '+(k-1) }}</button>
      </div>
      <div class="strip">
        <span v-for="(n,j) in data" :key="j" :class="{past:j<i,here:j===i}">
          <b>{{ n }}</b>{{ j<i ? '已读' : j===i ? '待读' : '未到' }}
        </span>
        <span v-if="empty">没有元素</span>
        <span class="end" :class="{here:done}"><b>n={{ data.length }}</b>上界</span>
      </div>
      <div class="state" :class="{wrong:carried!==expected}">
        <span>前 {{ i }} 项的正数和 <b>{{ expected }}</b></span>
        <span>{{ done ? '循环结果 %sum' : '本轮参数 %s' }} = <b class="actual">{{ carried }}</b></span>
      </div>
      <div class="story" v-if="done">{{ empty ? '第一次检查就到达上界，从初值直接取得结果。' : '到达上界，最后一次回传的数成为结果。' }}</div>
      <div class="story" v-else>
        <div>{{ value }} {{ value > 0 ? '> 0，做加法' : '≤ 0，保留原值' }}，%next = {{ next }}</div>
        <div>yield {{ old ? '%s' : '%next' }}　→　{{ i+1===data.length ? '结果' : '下一轮' }} <b>{{ old ? carried : next }}</b></div>
      </div>
      <div v-if="carried!==expected" class="alert">已经读过的正数没有全部计入。</div>
      <div v-else-if="old && !done && value>0" class="alert">本轮算出的增量会在回传时丢失。</div>
    </div>
    <figcaption>按程序语义逐步推演。切换回传值时，从头重算到所选位置。</figcaption>
  </figure>
</template>

<style scoped>
.prefix-trace{margin:1.4rem 0;padding:clamp(10px,3vw,20px);border:1px solid var(--vp-c-divider);border-radius:14px;font-size:14px;line-height:1.65}
.row,.strip,.state{display:flex;flex-wrap:wrap;align-items:center;gap:7px}
button{font:inherit;padding:5px 11px;border:1px solid var(--vp-c-divider);border-radius:7px;min-height:36px}
.mode{margin-top:8px}
.mode button,.strip b,.state b{font-family:var(--vp-font-family-mono)}
button[aria-pressed=true],.here{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);border-color:currentColor}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
.steps{margin:14px 0 10px;padding-top:14px;border-top:1px solid var(--vp-c-divider)}
.steps button{flex:1;padding:4px;white-space:nowrap}
.strip{align-items:stretch;text-align:center;color:var(--vp-c-text-2);font-size:12px}
.strip span{flex:1;padding:6px 0;border-radius:6px;border-bottom:3px solid var(--vp-c-divider)}
.strip b{display:block;font-size:18px}
.strip .past{background:var(--vp-c-default-soft)}
.strip .here{border-bottom-color:currentColor}
.strip .end{border-left:2px dashed var(--vp-c-text-3);margin-left:7px}
.state{margin:14px 0 9px;justify-content:space-between}
.state b{font-size:17px}
.story{border-left:3px solid var(--vp-c-brand-1);padding:3px 10px}
.alert,.wrong .actual{color:var(--vp-c-danger-1)}
.alert{margin-top:10px}
figcaption{margin-top:12px;color:var(--vp-c-text-2);font-size:13px}
</style>
