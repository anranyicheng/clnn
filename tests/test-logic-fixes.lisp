;;;; test-logic-fixes.lisp
;;;;
;;;; 逻辑缺陷修复回归测试：layer-norm 的 dgamma/dbeta、dropout 推理态残留
;;;; 掩码、avg-pool2d 非连续梯度、cosine 零向量梯度、ce-loss 标签形状、
;;;; param-count 容器内冻结层、copy-network 配置/训练态保真、
;;;; build-model 的 BN 初始化与干跑副作用。
;;;;
;;;; 用法（需先加载系统）:
;;;;   sbcl --dynamic-space-size 4096 --non-interactive \
;;;;        --eval '(require :asdf)' --eval '(asdf:load-system :clnn)' \
;;;;        --load tests/test-logic-fixes.lisp
;;;;
;;;; 加载即执行，末尾打印 "逻辑修复测试: N PASS, M FAIL"。

(in-package #:nn)

(defun lf-maxdiff (a b)
  (let* ((ha (vt-to-list (vt-flatten a)))
         (hb (vt-to-list (vt-flatten b)))
         (m 0.0d0))
    (loop for x in ha for y in hb
          do (setf m (max m (abs (- x y)))))
    m))

(defun lf-all-finite-p (tensor)
  (every (lambda (v) (and (= v v) (< (abs v) 1d100)))
         (vt-to-list (vt-flatten tensor))))

(defmacro lf-assert (form)
  `(unless ,form (error "断言失败: ~s" ',form)))

(defmacro lf-signals (form)
  `(handler-case (progn ,form nil)
     (error () t)))

(defparameter *lf-pass* 0)
(defparameter *lf-fail* 0)

(defmacro lf (id name &body body)
  `(handler-case
       (progn ,@body
              (incf *lf-pass*)
              (format t "  [PASS] ~a ~a~%" ,id ,name))
     (error (e)
       (incf *lf-fail*)
       (format t "  [FAIL] ~a ~a  -> ~a~%" ,id ,name e))))

(format t "~%~%===== 逻辑缺陷修复测试 =====~%")

;;; ---------------------------------------------------------------
;;; 1. layer-norm: gamma != 1 时 dgamma/dbeta 必须直接对 grad-output 求和
;;; ---------------------------------------------------------------
(lf "LOGIC-1" "layer-norm dgamma/dbeta 与数值梯度一致（gamma≠1）"
  (let* ((x (vt-random-normal '(2 4)))
         (ln (make-layer-norm '(4)))
         (go (vt-random-normal '(2 4)))
         (eps 1d-6))
    ;; 先 forward 触发 gamma/beta 惰性初始化，再改成非 1 的 gamma
    (forward ln x)
    (setf (ln-gamma ln)
          (vt-from-sequence '(2.0d0 -3.0d0 0.5d0 1.5d0)))
    (forward ln x)
    (let* ((dx (backward ln go))
           (an-g (vt-to-list (ln-dgamma ln)))
           (an-b (vt-to-list (ln-dbeta ln)))
           (an-x (vt-to-list (vt-flatten dx)))
           (f (lambda () (vt-item (vt-sum (vt-* (forward ln x) go)))))
           (max-err 0.0d0)
           (all-ok t))
      (dotimes (j 4)
        ;; dgamma
        (let* ((g (ln-gamma ln))
               (o (vt-ref g j))
               (num (/ (- (progn (setf (vt-ref g j) (+ o eps)) (funcall f))
                          (progn (setf (vt-ref g j) (- o eps)) (funcall f)))
                       (* 2.0d0 eps))))
          (setf (vt-ref g j) o)
          (setf max-err (max max-err (abs (- (nth j an-g) num)))))
        ;; dbeta
        (let* ((b (ln-beta ln))
               (o (vt-ref b j))
               (num (/ (- (progn (setf (vt-ref b j) (+ o eps)) (funcall f))
                          (progn (setf (vt-ref b j) (- o eps)) (funcall f)))
                       (* 2.0d0 eps))))
          (setf (vt-ref b j) o)
          (setf max-err (max max-err (abs (- (nth j an-b) num))))))
      ;; dx 数值梯度
      (dotimes (i 2)
        (dotimes (j 4)
          (let* ((xc (vt-copy x))
                 (o (vt-ref xc i j))
                 (num (/ (- (progn (setf (vt-ref xc i j) (+ o eps))
                                  (vt-item (vt-sum (vt-* (forward ln xc) go))))
                           (progn (setf (vt-ref xc i j) (- o eps))
                                  (vt-item (vt-sum (vt-* (forward ln xc) go)))))
                        (* 2.0d0 eps)))
                 (ana (nth (+ (* i 4) j) an-x)))
            (setf all-ok (and all-ok (< (abs (- ana num)) 1d-5))))))
      (lf-assert all-ok)
      (lf-assert (< max-err 1d-5)))))

;;; ---------------------------------------------------------------
;;; 2. dropout：推理态 forward 必须清除训练态残留的 mask
;;; ---------------------------------------------------------------
(lf "LOGIC-2" "dropout 推理态 forward/backward 不沿用旧 mask"
  (let* ((x (vt-random-normal '(4 4)))
         (d (make-dropout 0.5d0))
         (g (vt-random-normal '(4 4))))
    (with-training t
      (forward d x))
    (with-training nil
      (let ((y (forward d x)))
        (lf-assert (< (lf-maxdiff y x) 1d-12))
        (let ((dx (backward d g)))
          (lf-assert (< (lf-maxdiff dx g) 1d-12)))))))

;;; ---------------------------------------------------------------
;;; 3. avg-pool2d：非连续 grad-output 的 backward
;;; ---------------------------------------------------------------
(lf "LOGIC-3" "avg-pool2d backward 处理非连续 grad-output"
  (let* ((ap (make-avg-pool2d '(2 2) :stride '(2 2)))
         (x (vt-random-normal '(1 1 4 4)))
         (base (vt-random-normal '(1 1 2 2)))
         (go (vt-transpose base '(0 1 3 2))))
    (lf-assert (not (vt-contiguous-p go)))
    (lf-assert (equal (vt-shape go) '(1 1 2 2)))
    (forward ap x)
    (let ((dx1 (backward ap go)))
      (forward ap x)
      (let ((dx2 (backward ap (vt-contiguous go))))
        (lf-assert (< (lf-maxdiff dx1 dx2) 1d-12))))))

;;; ---------------------------------------------------------------
;;; 4. cosine-similarity-loss：零向量 predicted 不得产生 NaN 梯度
;;; ---------------------------------------------------------------
(lf "LOGIC-4" "cosine loss 零向量梯度有限（无 NaN）"
  (let* ((loss (make-cosine-similarity-loss))
         (p (vt-zeros '(2 3)))
         (tgt (vt-reshape (vt-from-sequence
                           '(1.0d0 0.0d0 0.0d0 0.0d0 1.0d0 0.0d0))
                          '(2 3))))
    (lf-assert (< (abs (- (vt-item (compute-loss loss p tgt)) 1.0d0)) 1d-12))
    (let ((g (compute-loss-gradient loss p tgt)))
      (lf-assert (lf-all-finite-p g))
      (lf-assert (equal (vt-shape g) '(2 3))))))

;;; ---------------------------------------------------------------
;;; 5. ce-loss：标签形状必须严格为 (B,)
;;; ---------------------------------------------------------------
(lf "LOGIC-5" "ce-loss 拒绝 2D / 多余 / 不足标签"
  (let* ((loss (make-ce-loss))
         (logits (vt-random-normal '(2 5))))
    (lf-assert (lf-signals
                (compute-loss loss logits
                              (vt-reshape (vt-from-sequence
                                           '(0 1 2 3 4 0 1 2 3 4)
                                           :dtype :int64) '(2 5)))))
    (lf-assert (lf-signals
                (compute-loss loss logits
                              (vt-from-sequence
                               '(0 1 2 3 4 0 1 2 3 4)
                               :dtype :int64))))
    (lf-assert (lf-signals
                (compute-loss loss logits
                              (vt-from-sequence '(0) :dtype :int64))))
    ;; 合法 1D (B,) 仍正常
    (let ((good (vt-from-sequence '(0 4) :dtype :int64)))
      (lf-assert (lf-all-finite-p
                  (compute-loss-gradient loss logits good))))))

;;; ---------------------------------------------------------------
;;; 6. param-count :trainable-only t 对容器层按 OWNER 过滤
;;; ---------------------------------------------------------------
(lf "LOGIC-6a" "param-count 容器内冻结子层（sequential/residual/rnn-sequence/transformer）"
  ;; sequential
  (let* ((m (make-sequential))
         (d1 (make-dense 3 :in-dim 4))
         (d2 (make-dense 2 :in-dim 3)))
    (seq-add! m d1)
    (seq-add! m d2)
    (build-model m (vt-zeros '(1 4)))
    (let ((total (param-count m)))
      (lf-assert (= total 23))
      (setf (layer-trainable-p d1) nil)
      (lf-assert (= (param-count m) 23))
      (lf-assert (= (param-count m :trainable-only t) 8))))
  ;; residual：冻结内部 block
  (let ((r (make-residual (make-dense 2 :in-dim 2))))
    (build-model r (vt-zeros '(1 2)))
    (lf-assert (= (param-count r) 6))
    (setf (layer-trainable-p (residual-block r)) nil)
    (lf-assert (zerop (param-count r :trainable-only t))))
  ;; rnn-sequence：冻结内部 cell
  (let ((r (make-rnn-sequence 2 3)))
    (build-model r)
    (lf-assert (> (param-count r) 0))
    (setf (layer-trainable-p (rnn-seq-cell r)) nil)
    (lf-assert (zerop (param-count r :trainable-only t))))
  ;; transformer-block：冻结 ffn1
  (let* ((tb (make-transformer-block 4 1 :ffn-dim 8))
         (x (vt-zeros '(1 2 4))))
    (build-model tb x)
    (let* ((total (param-count tb))
           (ffn1-count (param-count (tb-ffn1 tb))))
      (lf-assert (> total ffn1-count))
      (setf (layer-trainable-p (tb-ffn1 tb)) nil)
      (lf-assert (= (param-count tb :trainable-only t)
                    (- total ffn1-count))))))

;;; ---------------------------------------------------------------
;;; 7. copy-network：配置与训练态保真
;;; ---------------------------------------------------------------
(lf "LOGIC-7a" "copy-network 保留 dense weight-init/bias-init"
  (let* ((d (make-dense 3 :in-dim 4
                        :weight-init (make-zeros-init)
                        :bias-init (make-zeros-init)))
         (c (copy-network d))
         (x (vt-ones '(1 4))))
    (lf-assert (typep (dense-weight-init c) 'zeros-init))
    (lf-assert (typep (dense-bias-init c) 'zeros-init))
    (lf-assert (< (lf-maxdiff (forward d x) (vt-zeros '(1 3))) 1d-12))
    (lf-assert (< (lf-maxdiff (forward c x) (vt-zeros '(1 3))) 1d-12))))

(lf "LOGIC-7b" "copy-network 保留 transformer drop1/drop2 的修改后 p"
  (let* ((tb (make-transformer-block 4 1 :ffn-dim 8 :dropout-rate 0.1d0))
         (c (progn
              (setf (dropout-p (tb-drop1 tb)) 0.0d0)
              (setf (dropout-p (tb-drop2 tb)) 0.25d0)
              (copy-network tb))))
    (lf-assert (not (eq (tb-drop1 tb) (tb-drop1 c))))
    (lf-assert (= (dropout-p (tb-drop1 c)) 0.0d0))
    (lf-assert (= (dropout-p (tb-drop2 c)) 0.25d0))))

(lf "LOGIC-7c" "copy-network 保留层的局部 training 覆盖"
  (let ((d (make-dense 2 :in-dim 2))
        (d2 (make-dense 2 :in-dim 2)))
    (set-global-training! t)
    (set-training! d nil)
    (let ((c (copy-network d))
          (c2 (copy-network d2)))
      (lf-assert (slot-boundp c 'training))
      (lf-assert (null (training-p c)))
      ;; 未设置过的层拷贝后仍跟随全局
      (lf-assert (not (slot-boundp c2 'training)))
      (lf-assert (training-p c2))
      (set-global-training! t))))

;;; ---------------------------------------------------------------
;;; 8. build-model：BN/LN 参数无 dummy 也能初始化；干跑不污染 BN 统计量
;;; ---------------------------------------------------------------
(lf "LOGIC-8a" "build-model 无 dummy 初始化 BN / LN 参数"
  (let* ((m (make-sequential))
         (bn (make-batch-norm 2))
         (ln (make-layer-norm '(3))))
    (seq-add! m bn)
    (seq-add! m ln)
    (lf-assert (zerop (param-count m)))
    (build-model m)
    (lf-assert (and (bn-gamma bn) (bn-beta bn)
                    (bn-running-mean bn) (bn-running-var bn)))
    (lf-assert (and (ln-gamma ln) (ln-beta ln)))
    (lf-assert (= (param-count m) (+ (* 2 2) (* 2 3))))
    (lf-assert (< (lf-maxdiff (bn-running-mean bn) (vt-zeros '(2))) 1d-12))
    (lf-assert (< (lf-maxdiff (bn-running-var bn) (vt-ones '(2))) 1d-12))))

(lf "LOGIC-8b" "build-model dummy 干跑不污染 BN running 统计量"
  (let* ((m (make-sequential))
         (bn (make-batch-norm 2))
         (d (make-dense 2 :in-dim 2)))
    (seq-add! m bn)
    (seq-add! m d)
    ;; 即使显式训练态也不得被 dummy 输入改写运行统计量
    (set-training! bn t)
    (build-model m (vt-zeros '(4 2)))
    (lf-assert (< (lf-maxdiff (bn-running-mean bn) (vt-zeros '(2))) 1d-12))
    (lf-assert (< (lf-maxdiff (bn-running-var bn) (vt-ones '(2))) 1d-12))))

(format t "~%逻辑修复测试: ~d PASS, ~d FAIL~%" *lf-pass* *lf-fail*)
#+sbcl (when (plusp *lf-fail*) (sb-ext:exit :code 1))
