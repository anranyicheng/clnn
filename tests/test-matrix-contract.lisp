;;;; test-matrix-contract.lisp
;;;;
;;;; 「非连续输入 × 训练/推理态 × 冻结/拷贝」组合矩阵契约测试。
;;;;
;;;; 对每一类层验证以下交叉性质：
;;;;   1. 非连续输入视图（转置视图）与等值连续张量的 forward / backward
;;;;      （dx 与全部参数梯度）逐位一致；
;;;;   2. 非连续 grad-output 视图与连续拷贝的 backward 一致；
;;;;       （1 与 2 同时成立，即输入和 grad-output 都非连续）
;;;;   3. 全局训练态 T/NIL 下（dropout/BN 行为不同）以上一致性仍成立，
;;;;      且 BN 的运行统计量更新/保持、dropout 的推理态恒等反传符合契约；
;;;;   4. 冻结（trainable=nil）在两种模式下都只冻结参数、不阻止梯度覆盖写，
;;;;      optimizer 更新后冻结参数逐位不变，param-count :trainable-only 为 0；
;;;;   5. copy-network 在两种模式下与源层前向/反向逐位一致、参数深拷贝
;;;;      （非同一对象、互相修改不串扰）、运行统计量/配置独立且保真。
;;;;
;;;; 用法（需先加载系统）:
;;;;   sbcl --dynamic-space-size 4096 --non-interactive \
;;;;        --eval '(require :asdf)' --eval '(asdf:load-system :clnn)' \
;;;;        --load tests/test-matrix-contract.lisp

(in-package #:nn)

(defparameter *mc-pass* 0)
(defparameter *mc-fail* 0)

(defmacro mc-check (name form)
  `(handler-case
       (if ,form
           (progn (incf *mc-pass*) (format t "  [PASS] ~a~%" ,name))
           (progn (incf *mc-fail*) (format t "  [FAIL] ~a（返回 NIL）~%" ,name)))
     (error (e)
       (incf *mc-fail*)
       (format t "  [FAIL] ~a（错误：~a）~%" ,name e))))

(defmacro mc-with-seed ((seed) &body body)
  `(let ((*random-state* #+sbcl (sb-ext:seed-random-state ,seed)
                         #-sbcl *random-state*))
     ,@body))

(defun md (a b)
  "两个张量的 max|a-b|；类型/形状不匹配返回 999。"
  (cond
    ((and (null a) (null b)) 0.0d0)
    ((and (vt-p a) (vt-p b))
     (if (equal (vt-shape a) (vt-shape b))
         (vt-item (vt-amax (vt-abs (vt-- a b))))
         999.0d0))
    ((and (numberp a) (numberp b)) (abs (- a b)))
    (t 999.0d0)))

(defun values-diff (xs ys)
  "比较多返回值结果列表（只比较 VT / NIL / 数字）。"
  (if (/= (length xs) (length ys))
      999.0d0
      (let ((m 0.0d0))
        (loop for a in xs for b in ys
              do (setf m (max m (md a b))))
        m)))

(defun grad-list-diff (l1 l2)
  (let ((g1 (grads l1)) (g2 (grads l2)))
    (if (/= (length g1) (length g2))
        999.0d0
        (let ((m 0.0d0))
          (loop for a in g1 for b in g2
                do (setf m (max m (md (cdr a) (cdr b)))))
          m))))

(defun param-list-diff (l1 l2)
  (let ((p1 (params l1)) (p2 (params l2)))
    (if (/= (length p1) (length p2))
        999.0d0
        (let ((m 0.0d0))
          (loop for a in p1 for b in p2
                do (setf m (max m (md (third a) (third b)))))
          m))))

(defun snapshot-params (layer)
  (mapcar (lambda (p)
            (list (second p) (and (third p) (vt-copy (third p)))))
          (params layer)))

(defun snapshot-diff (layer snap)
  "比较当前参数与快照（按名称顺序）。"
  (let ((cur (params layer)))
    (if (/= (length cur) (length snap))
        999.0d0
        (let ((m 0.0d0))
          (loop for p in cur for s in snap
                do (setf m (max m (md (third p) (second s)))))
          m))))

(defun tensor-first (tensor)
  (let ((r (length (vt-shape tensor))))
    (case r
      (1 (vt-ref tensor 0))
      (2 (vt-ref tensor 0 0))
      (3 (vt-ref tensor 0 0 0))
      (4 (vt-ref tensor 0 0 0 0))
      (t (error "tensor-first: 不支持 rank ~a" r)))))

(defun set-tensor-first! (tensor v)
  (let ((r (length (vt-shape tensor))))
    (case r
      (1 (setf (vt-ref tensor 0) v))
      (2 (setf (vt-ref tensor 0 0) v))
      (3 (setf (vt-ref tensor 0 0 0) v))
      (4 (setf (vt-ref tensor 0 0 0 0) v))
      (t (error "set-tensor-first!: 不支持 rank ~a" r)))))

(defun param-owners (layer)
  (remove-duplicates (mapcar #'first (params layer))))

(defun freeze-all! (layer)
  (dolist (o (param-owners layer))
    (setf (layer-trainable-p o) nil)))

;;; 生成与 X 逻辑值完全相同、但物理布局非连续的转置视图。
;;; 对 rank<2 张量无法用转置造视图，原样返回（并另在测试中断言）。
(defun same-value-view (x)
  (if (listp x)
      (mapcar #'same-value-view x)
      (let* ((shape (vt-shape x))
             (r (length shape)))
        (if (< r 2)
            x
            (let* ((perm (append (loop for i below (- r 2) collect i)
                                 (list (1- r) (- r 2))))
                   (base (vt-contiguous (vt-transpose x perm))))
              (vt-transpose base perm))))))

(defun contig-copy (x)
  (if (listp x) (mapcar #'vt-contiguous x) (vt-contiguous x)))

(defun force-forward-init (layer x)
  (with-training t (forward layer x)))

;;; ---------------------------------------------------------------
;;; 层用例表
;;; ---------------------------------------------------------------
(defun make-matrix-cases ()
  (list
   (list :name "dense-relu(2d)"
         :build (lambda () (make-dense 4 :in-dim 5 :activation :relu))
         :input (lambda () (vt-random-normal '(3 5))))
   (list :name "dense-leaky(3d)"
         :build (lambda () (make-dense 4 :in-dim 5
                                       :activation :leaky-relu
                                       :leaky-alpha 0.2d0))
         :input (lambda () (vt-random-normal '(2 3 5))))
   (list :name "conv2d"
         :build (lambda () (make-conv2d 3 '(3 3) :in-channels 2
                                        :stride '(2 2) :padding '(1 1)))
         :input (lambda () (vt-random-normal '(2 2 6 6))))
   (list :name "max-pool2d"
         :build (lambda () (make-max-pool2d '(2 2) :stride '(2 2)))
         :input (lambda () (vt-random-normal '(1 2 6 6))))
   (list :name "avg-pool2d"
         :build (lambda () (make-avg-pool2d '(2 2) :stride '(2 2) :padding '(1 1)))
         :input (lambda () (vt-random-normal '(1 2 5 5))))
   (list :name "global-avg-pool2d"
         :build (lambda () (make-global-avg-pool2d))
         :input (lambda () (vt-random-normal '(2 3 4 4))))
   (list :name "batch-norm(2d)"
         :build (lambda () (make-batch-norm 4))
         :input (lambda () (vt-random-normal '(6 4))))
   (list :name "batch-norm(nd)"
         :build (lambda () (make-batch-norm 3))
         :input (lambda () (vt-random-normal '(2 3 4 4))))
   (list :name "layer-norm"
         :build (lambda ()
                  (let ((ln (make-layer-norm '(4))))
                    ;; 非默认仿射参数，避免 gamma=1 掩盖问题
                    (force-forward-init ln (vt-zeros '(2 4)))
                    (setf (ln-gamma ln)
                          (vt-from-sequence '(1.5d0 -2.0d0 0.5d0 3.0d0))
                          (ln-beta ln)
                          (vt-from-sequence '(0.2d0 -0.3d0 0.1d0 0.4d0)))
                    ln))
         :input (lambda () (vt-random-normal '(3 4))))
   (list :name "layer-norm(3d-norm2)"
         :build (lambda () (make-layer-norm '(3 4)))
         :input (lambda () (vt-random-normal '(2 3 4))))
   (list :name "flatten"
         :build (lambda () (make-flatten))
         :input (lambda () (vt-random-normal '(2 3 4))))
   (list :name "activation-relu"
         :build (lambda () (make-activation-layer :relu))
         :input (lambda () (vt-random-normal '(3 4))))
   (list :name "activation-softmax"
         :build (lambda () (make-activation-layer :softmax))
         :input (lambda () (vt-random-normal '(3 4))))
   (list :name "activation-log-softmax"
         :build (lambda () (make-activation-layer :log-softmax))
         :input (lambda () (vt-random-normal '(3 4))))
   (list :name "residual(dense)"
         :build (lambda () (make-residual
                            (make-dense 4 :in-dim 4 :activation :tanh)))
         :input (lambda () (vt-random-normal '(3 4))))
   (list :name "mha"
         :build (lambda ()
                  (make-multi-head-attention 8 2 :dropout-rate 0.0d0))
         :input (lambda ()
                  (let ((x (vt-random-normal '(2 3 8))))
                    (list x x x))))
   (list :name "sdpa"
         :build (lambda ()
                  (make-scaled-dot-product-attention :dropout-rate 0.0d0))
         :input (lambda ()
                  (let ((x (vt-random-normal '(2 3 8))))
                    (list x x x))))
   (list :name "lstm"
         :build (lambda () (make-lstm 5 4))
         :input (lambda () (vt-random-normal '(2 3 5))))
   (list :name "gru"
         :build (lambda () (make-gru 5 4))
         :input (lambda () (vt-random-normal '(2 3 5))))
   (list :name "rnn-cell"
         :build (lambda () (make-rnn-cell 3 4))
         :input (lambda () (vt-random-normal '(2 3))))
   (list :name "rnn-sequence"
         :build (lambda () (make-rnn-sequence 5 4))
         :input (lambda () (vt-random-normal '(2 3 5))))
   (list :name "embedding"
         :build (lambda () (make-embedding 5 4))
         :input (lambda ()
                  (vt-reshape
                   (vt-from-sequence '(0 2 1 4 0 3 2 1) :dtype :int64)
                   '(2 4))))
   (list :name "embedding-maxnorm"
         :build (lambda () (make-embedding 5 4 :max-norm 1.0d0 :scale-grad-by-freq t))
         :input (lambda ()
                  (vt-reshape
                   (vt-from-sequence '(0 2 1 4 0 3 2 1) :dtype :int64)
                   '(2 4))))
   (list :name "transformer-block"
         :build (lambda ()
                  (let ((tb (make-transformer-block 4 1 :ffn-dim 8
                                                    :dropout-rate 0.0d0)))
                    (setf (dropout-p (tb-drop1 tb)) 0.0d0
                          (dropout-p (tb-drop2 tb)) 0.0d0)
                    tb))
         :input (lambda () (vt-random-normal '(2 3 4))))
   (list :name "stop-gradient"
         :build (lambda () (make-stop-gradient))
         :input (lambda () (vt-random-normal '(3 4))))))

(defun begin-layer (build x)
  "构建层并用一次训练态前向初始化延迟参数（落定权重/统计量）。"
  (let ((l (funcall build)))
    (force-forward-init l (contig-copy x))
    l))

;;; ---------------------------------------------------------------
;;; 1. 非连续输入 × 训练/推理态（× 非连续 grad-output）
;;; ---------------------------------------------------------------
(defun run-forward (layer x mode &optional (seed 777))
  (mc-with-seed (seed)
    (with-training mode
      (forward layer x))))

(defun run-backward (layer g mode)
  (with-training mode
    (multiple-value-list (backward layer g))))

(defun compare-trial (build x mode &key (input-view nil) (grad-view nil))
  "返回 maxdiff（输出/dx/参数梯度一处不一致即失败）。"
  (let* ((base (begin-layer build x))
         (lA (copy-network base))
         (lB (copy-network base))
         (xA (if input-view (same-value-view x) x))
         (xB x)
         (yA (run-forward lA xA mode))
         (yB (run-forward lB xB mode)))
    (unless (zerop (md yA yB))
      (return-from compare-trial 999.0d0))
    (let ((g (vt-random-normal (vt-shape yA))))
      ;; 同时校验输出形状与非连续性前提
      (let* ((gA (if grad-view (same-value-view g) g))
             (gB g)
             (resA (run-backward lA gA mode))
             (resB (run-backward lB gB mode)))
        (max (md (first resA) (first resB))
             (values-diff resA resB)
             (grad-list-diff lA lB))))))

(defun test-noncontig-matrix ()
  (format t "~%-- 1. 非连续输入 × 训练/推理态 × 非连续 grad-output --~%")
  (dolist (case (make-matrix-cases))
    (let ((name (getf case :name))
          (build (getf case :build))
          (mkx (getf case :input)))
      (handler-case
          (let ((x (funcall mkx)))
            ;; 前提：rank>=2 的输入视图确实非连续
            (when (>= (length (vt-shape (if (listp x) (first x) x))) 2)
              (let ((v (same-value-view x)))
                (mc-check (format nil "~a: 视图前提（非连续且逻辑值相同）" name)
                          (and (if (listp v)
                                   (every (lambda (a b)
                                            (and (not (vt-contiguous-p a))
                                                 (zerop (md a b))))
                                          v x)
                                   (and (not (vt-contiguous-p v))
                                        (zerop (md v x))))))))
            (dolist (mode '(t nil))
              (let ((tag (format nil "~a[模式=~a]" name mode)))
                (mc-check (format nil "~a 非连续输入" tag)
                          (< (compare-trial build x mode :input-view t) 1d-10))
                (mc-check (format nil "~a 非连续 grad-output" tag)
                          (< (compare-trial build x mode :grad-view t) 1d-10))
                (mc-check (format nil "~a 非连续输入+grad-output" tag)
                          (< (compare-trial build x mode
                                            :input-view t :grad-view t)
                             1d-10)))))
        (error (e)
          (incf *mc-fail*)
          (format t "  [FAIL] ~a: 用例抛错 ~a~%" name e))))))

;;; ---------------------------------------------------------------
;;; 2. Dropout：非连续输入 × 训练/推理态 × 确定性随机流 × 拷贝
;;; ---------------------------------------------------------------
(defun test-dropout-matrix ()
  (format t "~%-- 2. Dropout 训练/推理态切换与非连续视图 --~%")
  (handler-case
      (let ((x (vt-random-normal '(4 5)))
            (xv (same-value-view (vt-random-normal '(4 5)))))
        ;; x 与 xv 逻辑值不同会影响对比；重新用同一值造视图
        (setf xv (same-value-view x))
        (dolist (p '(0.0d0 0.3d0 1.0d0))
          ;; 训练态：相同 seed 下 view 与连续张量得到同一 mask/缩放
          (let* ((d1 (make-dropout p))
                 (d2 (make-dropout p))
                 (y1 (run-forward d1 xv t 1234))
                 (y2 (run-forward d2 x t 1234)))
            (mc-check (format nil "dropout(p=~a) 训练态非连续输入输出一致" p)
                      (< (md y1 y2) 1d-12))
            (let ((g (vt-random-normal (vt-shape y1)))
                  (gv (same-value-view (vt-random-normal '(4 5)))))
              (setf gv (same-value-view g))
              (let ((dx1 (first (run-backward d1 gv t)))
                    (dx2 (first (run-backward d2 g t))))
                (mc-check (format nil "dropout(p=~a) 训练态非连续 grad-output 一致" p)
                          (< (md dx1 dx2) 1d-12)))))
          ;; 推理态：恒等前向/反传，且不得残留旧训练 mask
          (let ((d (make-dropout p)))
            (when (< p 1.0d0)
              (run-forward d x t 42))
            (let ((y (run-forward d x nil 42))
                  (g (vt-random-normal '(4 5))))
              (mc-check (format nil "dropout(p=~a) 推理态前向恒等" p)
                        (< (md y x) 1d-12))
              (mc-check (format nil "dropout(p=~a) 推理态反传恒等（无残留 mask）" p)
                        (< (md (first (run-backward d g nil)) g) 1d-12)))))
        ;; 拷贝：配置与模式状态保真；eval 输出一致；train 相同 seed 输出一致
        (let* ((d (make-dropout 0.4d0 :inverted nil
                                :name "drop-copy"))
               (g (vt-random-normal '(4 5))))
          (set-training! d nil)
          (let ((c (copy-network d)))
            (mc-check "dropout copy 保留 p/inverted/name/trainable/training"
                      (and (= (dropout-p c) 0.4d0)
                           (eq (dropout-inverted-p c) nil)
                           (equal (layer-name c) (copy-layer-name d))
                           (eq (layer-trainable-p c) (layer-trainable-p d))
                           (slot-boundp c 'training)
                           (null (training-p c))))
            (mc-check "dropout copy 推理态前向一致"
                      (< (md (run-forward d x nil) (run-forward c x nil)) 1d-12))
            (mc-check "dropout copy 推理态反传一致"
                      (< (md (first (run-backward d g nil))
                             (first (run-backward c g nil)))
                         1d-12))
            (set-training! d t)
            (set-training! c t)
            (mc-check "dropout copy 训练态（同 seed）前向一致"
                      (< (md (run-forward d x t 99) (run-forward c x t 99))
                         1d-12)))))
    (error (e)
      (incf *mc-fail*)
      (format t "  [FAIL] Dropout 矩阵抛错 ~a~%" e))))

;;; ---------------------------------------------------------------
;;; 3. BatchNorm：训练/推理态 × 非连续 × 冻结（参数 vs 运行统计量） × 拷贝
;;; ---------------------------------------------------------------
(defun test-bn-matrix ()
  (format t "~%-- 3. BatchNorm 训练/推理态 × 冻结 × 拷贝（2D/ND） --~%")
  (dolist (spec (list (list "bn-2d" 4 (vt-random-normal '(6 4)))
                      (list "bn-nd" 3 (vt-random-normal '(2 3 4 4)))))
    (destructuring-bind (name nf x) spec
      (handler-case
          (let ((xv (same-value-view x)))
            ;; 训练态：view 与 contig 输出/统计量一致
            (let* ((b1 (begin-layer (lambda () (make-batch-norm nf)) x))
                   (b2 (copy-network b1))
                   (y1 (run-forward b1 xv t))
                   (y2 (run-forward b2 x t)))
              (mc-check (format nil "~a 训练态非连续输入输出一致" name)
                        (< (md y1 y2) 1d-12))
              (mc-check (format nil "~a 训练态非连续输入运行统计量一致" name)
                        (and (< (md (bn-running-mean b1) (bn-running-mean b2)) 1d-12)
                             (< (md (bn-running-var b1) (bn-running-var b2)) 1d-12))))
            ;; 训练态 running 统计量应发生变化（用非零均值输入显式验证）
            (let ((b3 (begin-layer (lambda () (make-batch-norm nf))
                                   (vt-ones (vt-shape x)))))
              (let ((rm0 (vt-copy (bn-running-mean b3)))
                    (rv0 (vt-copy (bn-running-var b3))))
                (run-forward b3 (vt-ones (vt-shape x)) t)
                (mc-check (format nil "~a 训练态更新 running 统计量" name)
                          (or (> (md (bn-running-mean b3) rm0) 1d-9)
                              (> (md (bn-running-var b3) rv0) 1d-9)))))
            ;; 推理态不更新 running 统计量
            (let* ((b (begin-layer (lambda () (make-batch-norm nf)) x))
                   (rm0 (vt-copy (bn-running-mean b)))
                   (rv0 (vt-copy (bn-running-var b))))
              (run-forward b xv nil)
              (mc-check (format nil "~a 推理态不更新 running 统计量" name)
                        (and (zerop (md (bn-running-mean b) rm0))
                             (zerop (md (bn-running-var b) rv0)))))
            ;; 冻结 + 训练/推理 + 拷贝
            (dolist (mode '(t nil))
              (let ((b (begin-layer (lambda () (make-batch-norm nf)) x)))
                (freeze-all! b)
                (let ((c (copy-network b))
                      (snap (snapshot-params b))
                      (rm0 (vt-copy (bn-running-mean b))))
                  (let* ((y (run-forward b xv mode))
                         (g (same-value-view (vt-random-normal (vt-shape y)))))
                    (run-backward b g mode)
                    (update! b (make-sgd :lr 0.5d0))
                    (mc-check (format nil "~a[模式=~a] 冻结参数更新后不变" name mode)
                              (zerop (snapshot-diff b snap)))
                    (if mode
                        (mc-check (format nil "~a[训练态] 冻结不影响 running 统计量更新" name)
                                  (> (md (bn-running-mean b) rm0) 1d-9))
                        (mc-check (format nil "~a[推理态] 冻结且 running 不变" name)
                                  (zerop (md (bn-running-mean b) rm0)))))
                  (mc-check (format nil "~a[模式=~a] 冻结拷贝继承 trainable" name mode)
                            (every (lambda (o) (not (layer-trainable-p o)))
                                   (param-owners c)))
                  (mc-check (format nil "~a[模式=~a] 评估拷贝与源输出一致" name mode)
                            (< (md (run-forward b xv mode)
                                   (run-forward c x mode))
                               1d-12))
                  (mc-check (format nil "~a[模式=~a] 拷贝统计量独立" name mode)
                            (and (not (eq (bn-running-mean b) (bn-running-mean c)))
                                 (not (eq (bn-running-var b) (bn-running-var c)))))
                  (let ((c2 (copy-network c))
                        (c-before (vt-copy (bn-running-mean c))))
                    (setf (bn-running-mean c2)
                          (vt-const (vt-shape (bn-running-mean c2)) 42.0d0))
                    (mc-check (format nil "~a 拷贝 running-mean 互不串扰" name)
                              (and (< (md (bn-running-mean c) c-before) 1d-12)
                                   (> (md (bn-running-mean c2) c-before) 1.0d0))))))))
        (error (e)
          (incf *mc-fail*)
          (format t "  [FAIL] ~a 矩阵抛错 ~a~%" name e))))))

;;; ---------------------------------------------------------------
;;; 4. 冻结 × 全部参数化层 × 非连续 × 拷贝
;;; ---------------------------------------------------------------
(defun test-freeze-copy-matrix ()
  (format t "~%-- 4. 冻结/拷贝 × 非连续 × 训练/推理态 --~%")
  (dolist (case (make-matrix-cases))
    (let ((name (getf case :name))
          (build (getf case :build))
          (mkx (getf case :input)))
      (handler-case
          (let* ((x (funcall mkx))
                 (xv (same-value-view x))
                 (base (begin-layer build x))
                 (owners (param-owners base)))
            (if (null owners)
                ;; 无可训练参数层：拷贝仍要可前向/反向一致
                (let* ((c (copy-network base)))
                  (mc-check (format nil "~a（无参数）拷贝前向一致" name)
                            (< (md (run-forward base xv nil)
                                   (run-forward c x nil))
                               1d-12)))
                (progn
                  ;; 参数深拷贝：非同一张量；修改拷贝不影响源
                  (let ((c (copy-network base)))
                    (let ((ok t))
                      (loop for p1 in (params base)
                            for p2 in (params c)
                            for t1 = (third p1) for t2 = (third p2)
                            when (and t1 t2)
                              do (when (or (eq t1 t2)
                                           (not (equal (vt-shape t1)
                                                       (vt-shape t2))))
                                   (setf ok nil)))
                      (mc-check (format nil "~a 参数深拷贝（不同对象/形状一致）" name) ok))
                    ;; 修改拷贝第一参数，源不变
                    (let* ((p1 (first (params base)))
                           (p2 (first (params c)))
                           (t1 (third p1))
                           (t2 (third p2)))
                      (when (and t1 t2)
                        (let ((sum-before (vt-item (vt-sum t1))))
                          (set-tensor-first! t2 (+ (tensor-first t2) 5.0d0))
                          (mc-check (format nil "~a 拷贝参数修改不串扰源" name)
                                    (< (abs (- (vt-item (vt-sum t1))
                                              sum-before))
                                       1d-12)))))
                    ;; copy 的 trainable 继承
                    (mc-check (format nil "~a 拷贝继承 trainable 标志" name)
                              (eq (layer-trainable-p c)
                                  (layer-trainable-p base))))
                  ;; 双模式：冻结 + 非连续输入/grad + 更新
                  (dolist (mode '(t nil))
                    (let* ((frozen (copy-network base))
                           (control (copy-network base)))
                      (freeze-all! frozen)
                      (mc-check (format nil "~a[模式=~a] 冻结后 param-count=0" name mode)
                                (zerop (param-count frozen :trainable-only t)))
                      (mc-check (format nil "~a[模式=~a] 未冻结 param-count>0" name mode)
                                (> (param-count control :trainable-only t) 0))
                      (let ((snap (snapshot-params frozen)))
                        ;; 冻结层与非冻结层走完全相同的前向/反向（非连续）
                        (let* ((yf (run-forward frozen xv mode))
                               (gf (same-value-view (vt-random-normal (vt-shape yf)))))
                          (run-backward frozen gf mode)
                          (update! frozen (make-sgd :lr 0.5d0))
                          (mc-check (format nil "~a[模式=~a] 冻结参数更新后逐位不变" name mode)
                                    (zerop (snapshot-diff frozen snap))))
                        ;; 冻结层的梯度仍须覆盖写（不是 NIL / 不跳过 backward）
                        (let ((grad-ok t))
                          (loop for g in (grads frozen)
                                for p in (params frozen)
                                when (third p)
                                  do (unless (vt-p (cdr g)) (setf grad-ok nil)))
                          (mc-check (format nil "~a[模式=~a] 冻结层 backward 仍写梯度槽" name mode)
                                    grad-ok))
                        ;; 拷贝的冻结状态在训练循环后仍保持
                        (let ((fc (copy-network frozen)))
                          (mc-check (format nil "~a[模式=~a] 冻结层拷贝仍冻结" name mode)
                                    (and (zerop (param-count fc :trainable-only t))
                                         (< (md (run-forward frozen xv mode)
                                               (run-forward fc x mode))
                                            1d-12)))))
                      ;; 对照组：未冻结层更新后应有参数变化，且源 base 未被污染
                      (let ((snap-base (snapshot-params base)))
                        (let* ((yc (run-forward control xv mode))
                               (gc (same-value-view (vt-random-normal (vt-shape yc)))))
                          (run-backward control gc mode)
                          (update! control (make-sgd :lr 0.5d0))
                          (mc-check (format nil "~a[模式=~a] 未冻结层更新后参数发生位移" name mode)
                                    (> (snapshot-diff control snap-base) 1d-12))
                          (mc-check (format nil "~a[模式=~a] 拷贝更新不污染源参数" name mode)
                                    (zerop (snapshot-diff base snap-base))))))))))
        (error (e)
          (incf *mc-fail*)
          (format t "  [FAIL] ~a 冻结/拷贝矩阵抛错 ~a~%" name e))))))

;;; ---------------------------------------------------------------
;;; 5. 容器递归交叉：模型级 sequential × 冻结子层 × 非连续 × 拷贝 × 模式
;;; ---------------------------------------------------------------
(defun test-container-matrix ()
  (format t "~%-- 5. 模型级 sequential/transformer/rnn-sequence 交叉 --~%")
  (handler-case
      (let* ((m (make-sequential :name "matrix-net"))
             (d1 (make-dense 6 :in-dim 4 :activation :relu :name "d1"))
             (ln (make-layer-norm '(6) :name "ln"))
             (drop (make-dropout 0.2d0 :name "drop"))
             (d2 (make-dense 3 :in-dim 6 :activation :none :name "d2")))
        (seq-add! m d1) (seq-add! m ln) (seq-add! m drop) (seq-add! m d2)
        (let ((x (vt-random-normal '(4 4)))
              (xv (same-value-view (vt-random-normal '(4 4)))))
          (setf xv (same-value-view x))
          (force-forward-init m x)
          (dolist (mode '(t nil))
            (let* ((c (copy-network m))
                   (g (vt-random-normal '(4 3)))
                   (gv (same-value-view (vt-random-normal '(4 3)))))
              (setf gv (same-value-view g))
              (mc-check (format nil "模型[模式=~a] 非连续输入+grad 拷贝前向一致" mode)
                        (< (md (run-forward m xv mode 7)
                               (run-forward c x mode 7))
                           1d-12))
              (run-forward m x mode 7)
              (run-forward c x mode 7)
              (let ((res1 (run-backward m gv mode))
                    (res2 (run-backward c gv mode)))
                (mc-check (format nil "模型[模式=~a] 非连续 grad 拷贝反向一致" mode)
                          (and (< (md (first res1) (first res2)) 1d-12)
                               (zerop (grad-list-diff m c)))))))
        ;; 冻结子层：d1 冻结，ln 保持可训练
        (setf (layer-trainable-p d1) nil)
        (mc-check "模型冻结子层 param-count 按 owner 扣除"
                  (= (param-count m :trainable-only t)
                     (- (param-count m) (param-count d1))))
        ;; 训练一轮含 noncontig 输入/grad：d1 不变，d2 改变
        (force-forward-init m x)
        (let* ((w1 (vt-copy (dense-weights d1)))
               (w2 (vt-copy (dense-weights d2)))
               (y (run-forward m xv t 11))
               (gv (same-value-view (vt-random-normal (vt-shape y)))))
          (run-backward m gv t)
          (update! m (make-sgd :lr 0.1d0))
          (mc-check "模型冻结 d1 参数不变"
                    (zerop (md (dense-weights d1) w1)))
          (mc-check "模型未冻结 d2 参数发生变化"
                    (> (md (dense-weights d2) w2) 1d-12)))
        ;; 拷贝的冻结/训练状态保留
        (set-training! m t)
        (let ((c (copy-network m)))
          (mc-check "模型拷贝保留 d1 冻结与 training 状态"
                    (and (not (layer-trainable-p (first (seq-layers c))))
                         (training-p c)
                         (training-p (first (seq-layers c)))))
          (mc-check "模型拷贝层名列表保真"
                    (equal (seq-layer-names c) (seq-layer-names m))))))
    (error (e)
      (incf *mc-fail*)
      (format t "  [FAIL] 容器矩阵抛错 ~a~%" e)))
  ;; rnn-sequence 内部 cell 冻结 + 非连续输入/拷贝
  (handler-case
      (let* ((r (make-rnn-sequence 5 4))
             (x (vt-random-normal '(2 3 5)))
             (xv (same-value-view x)))
        (force-forward-init r x)
        (setf (layer-trainable-p (rnn-seq-cell r)) nil)
        (let ((snap (snapshot-params r)))
          (let* ((y (run-forward r xv t))
                 (g (same-value-view (vt-random-normal (vt-shape y)))))
            (run-backward r g t)
            (update! r (make-sgd :lr 0.5d0))
            (mc-check "rnn-sequence cell 冻结后参数不变" (zerop (snapshot-diff r snap)))
            (let ((c (copy-network r)))
              (mc-check "rnn-sequence 拷贝继承 cell 冻结且输出一致"
                        (and (not (layer-trainable-p (rnn-seq-cell c)))
                             (zerop (param-count c :trainable-only t))
                             (< (md (run-forward r xv t)
                                    (run-forward c xv t))
                                1d-12)))))))
    (error (e)
      (incf *mc-fail*)
      (format t "  [FAIL] rnn-sequence 矩阵抛错 ~a~%" e))))

;;; ---------------------------------------------------------------
(format t "~%~%===== 非连续 × 模式 × 冻结/拷贝 组合矩阵 =====~%")
(test-noncontig-matrix)
(test-dropout-matrix)
(test-bn-matrix)
(test-freeze-copy-matrix)
(test-container-matrix)

(format t "~%矩阵测试: ~d PASS, ~d FAIL~%" *mc-pass* *mc-fail*)
#+sbcl (when (plusp *mc-fail*) (sb-ext:exit :code 1))
