<template>
  <figure class="project">
    <figcaption><strong>教学方言里的两条线路</strong>　从定义到工具，从工具到调用</figcaption>
    <div class="paths">
      <section>
        <b>构建时 · 生成和链接</b>
        <div>
          <strong>MyOps.td</strong>
          操作、类型、属性与接口的定义
        </div>
        <small>↓　mlir-tblgen 按种类生成</small>
        <div class="generated">
          <strong>MyOps.h.inc</strong>操作类声明
          <strong>MyOps.cpp.inc</strong>访问器、解析打印、验证等实现
          <strong>MyInterfaces.*.inc</strong>接口声明与分派
        </div>
        <small>↓　由手写 C++ 包含</small>
        <div>
          <strong>MyOps.h · MyOps.cpp</strong>
          补上语义检查、接口方法与方言初始化，编成 MyIR 库
        </div>
        <small>↓　与驱动和 Pass 一起链接</small>
        <div><strong>course-opt</strong>包含教学方言的工具</div>
      </section>
      <section>
        <b>运行时 · 注册和执行</b>
        <div>
          <strong>src/driver.cpp</strong>启动工具，调用 registerMy
        </div>
        <small>↓　登记方言、扩展和 Pass</small>
        <div class="edit">
          <strong>Passes.cpp</strong>
          <em>本次修改</em>　Bounds 回答上界<br>
          Report 打印查询结果<br>
          Prove 决定能否消除比较<br>
          Expand 展开原计算
        </div>
        <small>↳　另调 registerPatterns</small>
        <div>
          <strong>Patterns.cpp</strong>
          注册模式 Pass，选用 C++、生成的 DRR 或读入的 PDL 规则
        </div>
        <small>↓　按命令选择要执行的 Pass</small>
        <div><strong>本次运行</strong>先报告上界，再尝试消除比较</div>
      </section>
    </div>
    <div class="check">
      <strong>工具外的调用者</strong>
      check.py 构建并回归原工程。guided.py 调用改过的工具，检查 IR 和 CPU 返回值。
    </div>
  </figure>
</template>

<style scoped>
.project {
  margin: 1.6rem 0; padding: 1rem; border-radius: 1rem; font-size: .92rem;
  line-height: 1.58; background: var(--vp-c-bg-soft); overflow-wrap: anywhere;
  border: 1px solid var(--vp-c-divider);
}
.paths { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,15rem),1fr)); gap: 1rem; margin: 1rem 0 }
.paths b, .project strong { display: block; color: var(--vp-c-text-1) }
.paths b { color: var(--vp-c-brand-1); margin-bottom: .55rem }
.paths strong { font-family: var(--vp-font-family-mono); font-size: .89rem }
.paths strong + strong { margin-top: .2rem }
.paths small { display: block; padding: .3rem 0 .3rem .5rem; font-size: .85rem; color: var(--vp-c-text-2) }
.paths div, .check { background: var(--vp-c-bg); border-radius: .55rem; padding: .65rem; border: 1px solid var(--vp-c-divider) }
.paths .generated { border-style: dashed }
.paths .edit { border-color: var(--vp-c-brand-1); box-shadow: inset 3px 0 var(--vp-c-brand-1) }
.edit em { color: var(--vp-c-brand-1); font-style: normal; font-weight: 600 }
</style>
