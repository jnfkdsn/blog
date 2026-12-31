<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["旧批分发","只换整数","新批完成","旧批再返回"]
const status=computed(()=>[
 ['2 · 3/64','4 · 5/64','—','—'],
 ['2 · 3/64','4 · 5/64','4 · 3/64','2 · 5/64'],
 ['2 · 3/64','4 · 5/64','4 · 5/64','2 · 3/64'],
 ['2 · 3/64','4 · 5/64','4 · 5/64','2 · 3/64']
][pick.value])
</script>

<template>
  <figure class="di cp ep" data-demo="EpochSwap">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">第 0 槽 · 逻辑专家与解释整数的比例</div>
    <div class="cells" style="--n:2">
      <b>秩 1</b><b>秩 2</b>
      <div v-for="(x,i) in status" :key="i" :class="{on:pick===2?i>1:i===1,mark:pick===1&&i>1}">
        {{i<2?'v0':'v1'}}<br>{{x}}
      </div>
    </div>
    <div class="state">第 5 批 · B 交给秩 2 处理两项</div>
    <div v-if="pick>=2" class="state">第 6 批 · B 分给秩 1、2 各一项</div>
    <div class="readout" aria-live="polite">{{['旧批在秩 2 等专家 4，新空间尚未使用。','秩 1 的新整数已到，比例仍是 3/64。此时不能发布。','新表先完成，旧槽还不能覆盖。','旧表仍可读。确认最后一次读取后才可释放。'][pick]}}</div>
    <figcaption>第二幅是故意使用错误比例的对照。其余三幅按版本寻找实际权重。两秩的第 1 槽都保持不变。</figcaption>
  </figure>
</template>
