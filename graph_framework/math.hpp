//------------------------------------------------------------------------------
///  @file math.hpp
///  @brief Defined basic math functions.
//------------------------------------------------------------------------------

#ifndef math_h
#define math_h

#include <cmath>
#include <numbers>

#include "node.hpp"

namespace graph {
//******************************************************************************
//  Sqrt node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A sqrt node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    class sqrt_node final : public straight_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] a Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *a) {
            return "sqrt" + jit::format_to_string(reinterpret_cast<size_t> (a));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a sqrt node.
///
///  @param[in] x Argument.
//------------------------------------------------------------------------------
        sqrt_node(shared_leaf<T, SAFE_MATH> x) :
        straight_node<T, SAFE_MATH> (x, sqrt_node::to_string(x.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of sqrt.
///
///  result = sqrt(x)
///
///  @returns The value of sqrt(x).
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> result = this->arg->evaluate();
            result.sqrt();
            return result;
        }

//------------------------------------------------------------------------------
///  @brief Reduce the sqrt(x).
///
///  @returns Reduced graph from sqrt.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            auto ac = constant_cast(this->arg);
            
            if (ac.get()) {
                if (ac->is(0) || ac->is(1)) {
                    return this->arg;
                }
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto ap1 = piecewise_1D_cast(this->arg);
            if (ap1.get()) {
                return piecewise_1D(this->evaluate(),
                                    ap1->get_arg());
            }

            auto ap2 = piecewise_2D_cast(this->arg);
            if (ap2.get()) {
                return piecewise_2D(this->evaluate(),
                                    ap2->get_num_columns(),
                                    ap2->get_left(),
                                    ap2->get_right());
            }

//  Handle cases like sqrt(c*x) where c is constant or cases like sqrt((x^a)*y).
//  Note that we need to disable this reduction if C is a negative real or
//  a == 2.
            auto am = multiply_cast(this->arg);
            if (am.get()) {
                if (am->get_left()->is_constant()) {
                    if constexpr (jit::complex_scalar<T>) {
                        return sqrt(am->get_left()) *
                               sqrt(am->get_right());
                    } else {
                        if (!am->get_left()->evaluate().is_negative()) {
                            return sqrt(am->get_left()) *
                                   sqrt(am->get_right());
                        }
                    }
                }

                auto amlp = pow_cast(am->get_left());
                auto amrp = pow_cast(am->get_right());
                if (amlp.get()) {
                    auto amlprc = constant_cast(amlp->get_right());
                    if (amlprc.get() && !amlprc->is(2)) {
                        return sqrt(am->get_left()) *
                               sqrt(am->get_right());
                    }
                } else if (amrp.get()) {
                    auto amrprc = constant_cast(amrp->get_right());
                    if (amrprc.get() && !amrprc->is(2)) {
                        return sqrt(am->get_left()) *
                               sqrt(am->get_right());
                    }
                }
            }

            auto ad = divide_cast(this->arg);
            if (ad.get()) {
//  sqrt((c1*x)/y) -> c2*sqrt(x/y)
                auto alm = multiply_cast(ad->get_left());
                if (alm.get() && alm->get_left()->is_constant()) {
                    return sqrt(alm->get_left()) *
                           sqrt(alm->get_right()/ad->get_right());
                }

//  Handle cases like sqrt(x^a/b) and sqrt(a/x^b) or sqrt(c/b) and sqrt(a/c)
//  where c is a constant.
                if (pow_cast(ad->get_left()).get()  ||
                    ad->get_left()->is_constant()   ||
                    pow_cast(ad->get_right()).get() ||
                    ad->get_right()->is_constant()) {
                    return sqrt(ad->get_left()) /
                           sqrt(ad->get_right());
                }
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d sqrt(a)/dx = 1/(2*sqrt(a))da/dx
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = this->arg->df(x)
                                     / (2.0*this->shared_from_this());
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto a = this->arg->compile(stream, registers,
                                            thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = sqrt";
                if constexpr (jit::use_cuda() && std::is_same<T, float>::value){
                    stream << "f";
                }
                stream <<"("
                       << registers[a.get()] << ")";
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = sqrt_cast(x);
            if (x_cast.get()) {
                return this->arg->is_match(x_cast->get_arg());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "\\sqrt{";
            this->arg->to_latex();
            std::cout << "}";
        }

//------------------------------------------------------------------------------
///  @brief Test if the node acts like a power of variable.
///
///  @returns True.
//------------------------------------------------------------------------------
        virtual bool is_power_like() const {
            return true;
        }

//------------------------------------------------------------------------------
///  @brief Get the base of a power.
///
///  @returns The base of a power like node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> get_power_base() {
            return this->arg;
        }

//------------------------------------------------------------------------------
///  @brief Get the exponent of a power.
///
///  @returns The exponent of a power like node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> get_power_exponent() const {
            return constant<T, SAFE_MATH> (static_cast<T> (0.5));
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return sqrt(this->arg->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"sqrt\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto a = this->arg->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[a.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Define sqrt convenience function.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Argument.
///  @returns A reduced sqrt node.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> sqrt(shared_leaf<T, SAFE_MATH> x) {
        auto temp = std::make_shared<sqrt_node<T, SAFE_MATH>> (x)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash();
             i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

///  Convenience type alias for shared sqrt nodes.
    template<jit::float_scalar T, bool SAFE_MATH=false>
    using shared_sqrt = std::shared_ptr<sqrt_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a sqrt node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic case.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_sqrt<T, SAFE_MATH> sqrt_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<sqrt_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Exp node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A exp node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    class exp_node final : public straight_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] a Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *a) {
            return "exp" + jit::format_to_string(reinterpret_cast<size_t> (a));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a exp node.
///
///  @param[in] x Argument.
//------------------------------------------------------------------------------
        exp_node(shared_leaf<T, SAFE_MATH> x) :
        straight_node<T, SAFE_MATH> (x, exp_node::to_string(x.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of exp.
///
///  result = exp(x)
///
///  @returns The value of exp(x).
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> result = this->arg->evaluate();
            result.exp();
            return result;
        }

//------------------------------------------------------------------------------
///  @brief Reduce the exp(x).
///
///  @returns Reduced graph from exp.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            if (constant_cast(this->arg).get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto ap1 = piecewise_1D_cast(this->arg);
            if (ap1.get()) {
                return piecewise_1D(this->evaluate(),
                                    ap1->get_arg());
            }

            auto ap2 = piecewise_2D_cast(this->arg);
            if (ap2.get()) {
                return piecewise_2D(this->evaluate(),
                                    ap2->get_num_columns(),
                                    ap2->get_left(),
                                    ap2->get_right());
            }

//  Reduce exp(log(x)) -> x
            auto a = log_cast(this->arg);
            if (a.get()) {
                return a->get_arg();
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d exp(a)/dx = exp(a)*da/dx
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = this->shared_from_this()*this->arg->df(x);
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto a = this->arg->compile(stream, registers,
                                            thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = ";
                if constexpr (SAFE_MATH) {
                    if constexpr (jit::complex_scalar<T>) {
                        stream << "real(";
                    }
                    stream << registers[a.get()];
                    if constexpr (jit::complex_scalar<T>) {
                        stream << ")";
                    }
                    stream << " < 709.8 ? ";
                }
                stream << "exp";
                if constexpr (jit::use_cuda() && std::is_same<T, float>::value){
                    stream << "f";
                }
                stream << "("  << registers[a.get()] << ")";
                if constexpr (SAFE_MATH) {
                    stream << " : ";
                    if constexpr (jit::complex_scalar<T>) {
                        jit::add_type<T> (stream);
                        stream << "(";
                    }
                    stream << jit::max_base<T> ();
                    if constexpr (jit::complex_scalar<T>) {
                        stream << ")";
                    }
                }
                stream << "";
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = exp_cast(x);
            if (x_cast.get()) {
                return this->arg->is_match(x_cast->get_arg());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "e^{\\left(";
            this->arg->to_latex();
            std::cout << "\\right)}";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return exp(this->arg->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"exp\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto a = this->arg->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[a.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Define exp convenience function.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Argument.
///  @returns A reduced exp node.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> exp(shared_leaf<T, SAFE_MATH> x) {
        auto temp = std::make_shared<exp_node<T, SAFE_MATH>> (x)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash();
             i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

///  Convenience type alias for shared exp nodes.
    template<jit::float_scalar T, bool SAFE_MATH=false>
    using shared_exp = std::shared_ptr<exp_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a exp node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic case.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_exp<T, SAFE_MATH> exp_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<exp_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Log node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A log node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  Note use templates here to defer this so it can use the operator functions.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    class log_node final : public straight_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] a Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *a) {
            return "log" + jit::format_to_string(reinterpret_cast<size_t> (a));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a log node.
///
///  @param[in] x Argument.
//------------------------------------------------------------------------------
        log_node(shared_leaf<T, SAFE_MATH> x) :
        straight_node<T, SAFE_MATH> (x, log_node::to_string(x.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of log.
///
///  result = log(x)
///
///  @returns The value of log(x).
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> result = this->arg->evaluate();
            result.log();
            return result;
        }

//------------------------------------------------------------------------------
///  @brief Reduce the log(x).
///
///  @returns Reduced graph from log.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            if (constant_cast(this->arg).get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto ap1 = piecewise_1D_cast(this->arg);
            if (ap1.get()) {
                return piecewise_1D(this->evaluate(),
                                    ap1->get_arg());
            }

            auto ap2 = piecewise_2D_cast(this->arg);
            if (ap2.get()) {
                return piecewise_2D(this->evaluate(),
                                    ap2->get_num_columns(),
                                    ap2->get_left(),
                                    ap2->get_right());
            }

//  Reduce log(exp(x)) -> x
            auto a = exp_cast(this->arg);
            if (a.get()) {
                return a->get_arg();
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d log(a)/dx = (da/dx)/a
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = this->arg->df(x)/this->arg;
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto a = this->arg->compile(stream, registers,
                                            thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = log";
                if constexpr (jit::use_cuda() && std::is_same<T, float>::value){
                    stream << "f";
                }
                stream << "("
                       << registers[a.get()] << ")";
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = log_cast(x);
            if (x_cast.get()) {
                return this->arg->is_match(x_cast->get_arg());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "\\ln{\\left(";
            this->arg->to_latex();
            std::cout << "\\right)}";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return log(this->arg->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"log\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto a = this->arg->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[a.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Define log convenience function.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Argument.
///  @returns A reduced log node.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> log(shared_leaf<T, SAFE_MATH> x) {
        auto temp = std::make_shared<log_node<T, SAFE_MATH>> (x)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash(); i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

///  Convenience type alias for shared log nodes.
    template<jit::float_scalar T, bool SAFE_MATH=false>
    using shared_log = std::shared_ptr<log_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a exp node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic case.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_log<T, SAFE_MATH> log_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<log_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Pow node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief An power node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    class pow_node final : public branch_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] l Argument node pointer.
///  @param[in] r Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *l,
                                     leaf_node<T, SAFE_MATH> *r) {
            return "pow" + jit::format_to_string(reinterpret_cast<size_t> (l))
                         + jit::format_to_string(reinterpret_cast<size_t> (r));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a power node.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
        pow_node(shared_leaf<T, SAFE_MATH> l,
                 shared_leaf<T, SAFE_MATH> r) :
        branch_node<T, SAFE_MATH> (l, r, pow_node::to_string(l.get(),
                                                             r.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of pow.
///
///  result = l^r
///
///  @returns The value of l^r.
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> l_result = this->left->evaluate();
            backend::buffer<T> r_result = this->right->evaluate();
            return backend::pow(l_result, r_result);
        }

//------------------------------------------------------------------------------
///  @brief Reduce a power node.
///
///  @returns A reduced power node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            auto lc = constant_cast(this->left);
            auto rc = constant_cast(this->right);

            if (rc.get() && rc->is(0)) {
                return one<T, SAFE_MATH> ();
            } else if (rc.get() && rc->is(1)) {
                return this->left;
            } else if (rc.get() && rc->is(0.5)) {
                return sqrt(this->left);
            } else if (rc.get() && rc->is(2)){
                auto sq = sqrt_cast(this->left);
                if (sq.get()) {
                    return sq->get_arg();
                }
            }

            if (lc.get() && rc.get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto pl1 = piecewise_1D_cast(this->left);
            auto pr1 = piecewise_1D_cast(this->right);
            if (pl1.get() && (rc.get() || pl1->is_arg_match(this->right))) {
                return piecewise_1D(this->evaluate(), pl1->get_arg());
            } else if (pr1.get() && (lc.get() || pr1->is_arg_match(this->left))) {
                return piecewise_1D(this->evaluate(), pr1->get_arg());
            }
            
            auto pl2 = piecewise_2D_cast(this->left);
            auto pr2 = piecewise_2D_cast(this->right);
            if (pl2.get() && (rc.get() || pl2->is_arg_match(this->right))) {
                return piecewise_2D(this->evaluate(),
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pr2.get() && (lc.get() || pr2->is_arg_match(this->left))) {
                return piecewise_2D(this->evaluate(),
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            }

//  Combine 2D and 1D piecewise constants if a row or column matches.
            if (pr2.get() && pr2->is_row_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.pow_row(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pr2.get() && pr2->is_col_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.pow_col(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pl2.get() && pl2->is_row_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.pow_row(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pl2.get() && pl2->is_col_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.pow_col(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            }

            auto lp = pow_cast(this->left);
//  Only run this reduction if the right is an integer constant value.
            if (lp.get() && rc.get() && rc->is_integer()) {
                return pow(lp->get_left(), lp->get_right()*this->right);
            }

//  Handle cases where (c*x)^a, (x*c)^a, (a*sqrt(b))^c and (a*b^c)^2.
//  These reductions only make sense if the power is constant.
            auto lm = multiply_cast(this->left);
            if (lm.get() && rc.get()) {
                if (lm->get_left()->is_constant()    ||
                    lm->get_right()->is_constant()   ||
                    sqrt_cast(lm->get_left()).get()  ||
                    sqrt_cast(lm->get_right()).get() ||
                    pow_cast(lm->get_left()).get()   ||
                    pow_cast(lm->get_right()).get()) {
                    return pow(lm->get_left(), this->right) *
                           pow(lm->get_right(), this->right);
                }

//  ((Sqrt(a)*b)*c)^d -> a^(d/2)*(b*c)^d
//  ((b*Sqrt(a))*c)^d -> a^(d/2)*(b*c)^d
                auto lmlm = multiply_cast(lm->get_left());
                if (lmlm.get()) {
                    if (lmlm->get_left()->is_constant()    ||
                        lmlm->get_right()->is_constant()   ||
                        sqrt_cast(lmlm->get_left()).get()  ||
                        sqrt_cast(lmlm->get_right()).get() ||
                        pow_cast(lmlm->get_left()).get()   ||
                        pow_cast(lmlm->get_right()).get()) {
                        return pow(lmlm->get_left(), this->right) *
                               pow(lmlm->get_right(), this->right) *
                               pow(lm->get_right(), this->right);
                    }
                }
            }

//  These reductions only make sense if the power is constant.
            auto ld = divide_cast(this->left);
            if (ld.get() && rc.get()) {
//  For even exponents e.
//  (-a/b)^e -> (a/b)^e
                auto ldlm = multiply_cast(ld->get_left());
                if (ldlm.get()) {
                    if (rc.get() &&
                        rc->evaluate().is_even()) {
                        if (ldlm->get_left()->is_constant()) {
                            return pow(ldlm->get_left(), this->right) *
                                   pow(ldlm->get_right()/ld->get_right(),
                                       this->right);
                        }
                    }
                    if (ldlm->get_left()->is_constant()    ||
                        ldlm->get_right()->is_constant()   ||
                        sqrt_cast(ldlm->get_left()).get()  ||
                        sqrt_cast(ldlm->get_right()).get() ||
                        pow_cast(ldlm->get_left()).get()   ||
                        pow_cast(ldlm->get_right()).get()) {
                        return pow(ldlm->get_left(), this->right) *
                               pow(ldlm->get_right(), this->right)/
                               pow(ld->get_right(), this->right);
                    }

                    auto ldlmlm = multiply_cast(ldlm->get_left());
                    if (ldlmlm.get()) {
                        if (ldlmlm->get_left()->is_constant()    ||
                            ldlmlm->get_right()->is_constant()   ||
                            sqrt_cast(ldlmlm->get_left()).get()  ||
                            sqrt_cast(ldlmlm->get_right()).get() ||
                            pow_cast(ldlmlm->get_left()).get()   ||
                            pow_cast(ldlmlm->get_right()).get()) {
                            return (pow(ldlmlm->get_left(), this->right)  *
                                    pow(ldlmlm->get_right(), this->right) *
                                    pow(ldlm->get_right(), this->right)) /
                                   pow(ld->get_right(), this->right);
                        }
                    }

                    auto ldlmrm = multiply_cast(ldlm->get_right());
                    if (ldlmrm.get()) {
                        if (ldlmrm->get_left()->is_constant()    ||
                            ldlmrm->get_right()->is_constant()   ||
                            sqrt_cast(ldlmrm->get_left()).get()  ||
                            sqrt_cast(ldlmrm->get_right()).get() ||
                            pow_cast(ldlmrm->get_left()).get()   ||
                            pow_cast(ldlmrm->get_right()).get()) {
                            return (pow(ldlmrm->get_left(), this->right)  *
                                    pow(ldlmrm->get_right(), this->right) *
                                    pow(ldlm->get_left(), this->right)) /
                                   pow(ld->get_right(), this->right);
                        }
                    }
                }
                
//  Handle cases where (c/x)^a, (x/c)^a, (a/sqrt(b))^c and (a/b^c)^2.
                if (ld->get_left()->is_constant()    ||
                    ld->get_right()->is_constant()   ||
                    sqrt_cast(ld->get_left()).get()  ||
                    sqrt_cast(ld->get_right()).get() ||
                    pow_cast(ld->get_left()).get()   ||
                    pow_cast(ld->get_right()).get()) {
                    return pow(ld->get_left(), this->right) /
                           pow(ld->get_right(), this->right);
                }

//  Handle cases where (a/(b*sqrt(c))), (a/(sqrt(c)*b)), (a/(b*c^d)), (a/(c^d*b))
                auto ldrm = multiply_cast(ld->get_right());
                if (ldrm.get()) {
                    if (ldrm->get_left()->is_constant()    ||
                        ldrm->get_right()->is_constant()   ||
                        sqrt_cast(ldrm->get_left()).get()  ||
                        sqrt_cast(ldrm->get_right()).get() ||
                        pow_cast(ldrm->get_left()).get()   ||
                        pow_cast(ldrm->get_right()).get()) {
                        return pow(ld->get_left(), this->right) /
                               (pow(ldrm->get_left(), this->right) *
                                pow(ldrm->get_right(), this->right));
                    }

                    auto ldrmlm = multiply_cast(ldrm->get_left());
                    if (ldrmlm.get()) {
                        if (ldrmlm->get_left()->is_constant()    ||
                            ldrmlm->get_right()->is_constant()   ||
                            sqrt_cast(ldrmlm->get_left()).get()  ||
                            sqrt_cast(ldrmlm->get_right()).get() ||
                            pow_cast(ldrmlm->get_left()).get()   ||
                            pow_cast(ldrmlm->get_right()).get()) {
                            return pow(ld->get_left(), this->right) /
                                   (pow(ldrmlm->get_left(), this->right)  *
                                    pow(ldrmlm->get_right(), this->right) *
                                    pow(ldrm->get_right(), this->right));
                        }
                    }

                    auto ldrmrm = multiply_cast(ldrm->get_right());
                    if (ldrmrm.get()) {
                        if (ldrmrm->get_left()->is_constant()    ||
                            ldrmrm->get_right()->is_constant()   ||
                            sqrt_cast(ldrmrm->get_left()).get()  ||
                            sqrt_cast(ldrmrm->get_right()).get() ||
                            pow_cast(ldrmrm->get_left()).get()   ||
                            pow_cast(ldrmrm->get_right()).get()) {
                            return pow(ld->get_left(), this->right) /
                                   (pow(ldrmrm->get_left(), this->right)  *
                                    pow(ldrmrm->get_right(), this->right) *
                                    pow(ldrm->get_left(), this->right));
                        }
                    }
                }

                if (is_variable_combinable(ld->get_left(),
                                           ld->get_right())) {
                    return pow(ld->get_left()->get_power_base(),
                               this->right*(ld->get_left()->get_power_exponent() -
                                            ld->get_right()->get_power_exponent()));
                }

                if (ldrm.get()) {
                    auto ldrmlm = multiply_cast(ldrm->get_left());
                    if (ldrmlm.get()) {
                        if (is_variable_combinable(ldrm->get_right(),
                                                   ldrmlm->get_right()->get_power_base())) {
                            return pow(ld->get_left()/ldrmlm->get_left(),
                                       this->right) /
                                   pow(ldrm->get_right()*ldrmlm->get_right(),
                                       this->right);
                        } else if (is_variable_combinable(ldrm->get_right(),
                                                          ldrmlm->get_left()->get_power_base())) {
                            return pow(ld->get_left()/ldrmlm->get_right(),
                                       this->right) /
                                   pow(ldrm->get_right()*ldrmlm->get_left(),
                                       this->right);
                        } else if (is_variable_combinable(ldrmlm->get_left(),
                                                          ldrmlm->get_right()->get_power_base()) ||
                                   is_variable_combinable(ldrmlm->get_right(),
                                                          ldrmlm->get_left()->get_power_base())) {
                             return pow(ld->get_left()/ldrm->get_right(),
                                        this->right) /
                                    pow(ldrmlm->get_left()*ldrmlm->get_right(),
                                        this->right);
                        }
                    }
                }
            }

//  Reduce sqrt(a)^b
            auto lsq = sqrt_cast(this->left);
            if (lsq.get()) {
                return pow(lsq->get_arg(),
                           this->right/2.0);
            }

//  Reduce exp(x)^n -> exp(n*x) when x is an integer.
            auto temp = exp_cast(this->left);
            if (temp.get() && rc.get() && rc->is_integer()) {
                return exp(this->right*temp->get_arg());
            }

            if constexpr (std::floating_point<T>) {
//  hypot(a,b)^2 -> a^2 + b^2
                auto lhp = hypot_cast(this->left);
                if (lhp.get() && rc.get() && rc->is(2)) {
                    return pow(lhp->get_left(), this->right) +
                    pow(lhp->get_right(), this->right);
                }

//  (a/hypot(b,c))^2 -> a^2/(b^2 + c^2)
//  (hypot(b,c)/a)^2 -> (b^2 + c^2)/a^2
                if (ld.get() && rc.get() && rc->is(2)) {
                    auto ldlhp = hypot_cast(ld->get_left());
                    auto ldrhp = hypot_cast(ld->get_right());
                    if (ldlhp.get()) {
                        return (pow(ldlhp->get_left(), static_cast<T> (2)) +
                                pow(ldlhp->get_right(), static_cast<T> (2))) /
                               pow(ld->get_right(), static_cast<T> (2));
                    } else if (ldrhp.get()) {
                        return pow(ld->get_left(), static_cast<T> (2)) /
                               (pow(ldrhp->get_left(), static_cast<T> (2)) +
                                pow(ldrhp->get_right(), static_cast<T> (2)));
                    }
                }
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d a^b/ dx = b*a^(b-1)*da/dx + ln(a)a^b*db/dx
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = pow(this->left, this->right - 1.0)
                                     * (this->right*this->left->df(x) +
                                        this->left*log(this->left)*this->right->df(x));
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto l = this->left->compile(stream, registers,
                                             thread_mem, usage);
                shared_leaf<T, SAFE_MATH> r;
                auto temp = constant_cast(this->right);
                if (!temp.get() || !temp->is_integer()) {
                    r = this->right->compile(stream, registers,
                                             thread_mem, usage);
                }

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = ";
                if (temp.get() && temp->is_integer()) {
                    stream << registers[l.get()];
                    const size_t end = static_cast<size_t> (std::real(this->right->evaluate().at(0)));
                    for (size_t i = 1; i < end; i++) {
                        stream << "*" << registers[l.get()];
                    }
                } else {
                    stream << "pow";
                    if constexpr (jit::use_cuda() &&
                                  std::is_same<T, float>::value){
                        stream << "f";
                    }
                    stream << "("
                           << registers[l.get()] << ", "
                           << registers[r.get()] << ")";
                }
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = pow_cast(x);
            if (x_cast.get()) {
                return this->left->is_match(x_cast->get_left()) &&
                       this->right->is_match(x_cast->get_right());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            auto use_brackets = !constant_cast(this->left).get() &&
                                !variable_cast(this->left).get();

            if (use_brackets) {
                std::cout << "\\left(";
            }
            this->left->to_latex();
            if (use_brackets) {
                std::cout << "\\right)";
            }
            std::cout << "^{";
            this->right->to_latex();
            std::cout << "}";
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"pow\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto l = this->left->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[l.get()] << ";" << std::endl;
                auto r = this->right->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[r.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Test if node acts like a variable.
///
///  @returns True if the node acts like a variable.
//------------------------------------------------------------------------------
        virtual bool is_all_variables() const {
            return this->left->is_all_variables() &&
                   (this->right->is_all_variables() ||
                    constant_cast(this->right).get());
        }

//------------------------------------------------------------------------------
///  @brief Test if the node acts like a power of variable.
///
///  @returns True.
//------------------------------------------------------------------------------
        virtual bool is_power_like() const {
            return true;
        }

//------------------------------------------------------------------------------
///  @brief Get the base of a power.
///
///  @returns The base of a power like node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> get_power_base() {
            return this->left;
        }

//------------------------------------------------------------------------------
///  @brief Get the exponent of a power.
///
///  @returns The exponent of a power like node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> get_power_exponent() const {
            return this->right;
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return pow(this->left->remove_pseudo(),
                           this->right->remove_pseudo());
            }
            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Build power node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> pow(shared_leaf<T, SAFE_MATH> l,
                                  shared_leaf<T, SAFE_MATH> r) {
        auto temp = std::make_shared<pow_node<T, SAFE_MATH>> (l, r)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash();
             i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

//------------------------------------------------------------------------------
///  @brief Build power node.
///
///  @tparam T         Base type of the calculation.
///  @tparam L         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, jit::float_scalar L, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> pow(const L l,
                                  shared_leaf<T, SAFE_MATH> r) {
        return pow(constant<T, SAFE_MATH> (static_cast<T> (l)), r);
    }

//------------------------------------------------------------------------------
///  @brief Build power node.
///
///  @tparam T         Base type of the calculation.
///  @tparam R         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, jit::float_scalar R, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> pow(shared_leaf<T, SAFE_MATH> l,
                                  const R r) {
        return pow(l, constant<T, SAFE_MATH> (static_cast<T> (r)));
    }

///  Convenience type alias for shared add nodes.
    template<jit::float_scalar T, bool SAFE_MATH=false>
    using shared_pow = std::shared_ptr<pow_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a power node.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<jit::float_scalar T, bool SAFE_MATH=false>
    shared_pow<T, SAFE_MATH> pow_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<pow_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Erf node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief An error function node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  Note use templates here to defer this so it can use the operator functions.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    class erf_node final : public straight_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] a Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *a) {
            return "erf" + jit::format_to_string(reinterpret_cast<size_t> (a));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a erf node.
///
///  @param[in] x Argument.
//------------------------------------------------------------------------------
        erf_node(shared_leaf<T, SAFE_MATH> x) :
        straight_node<T, SAFE_MATH> (x, erf_node::to_string(x.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of erf.
///
///  result = erf(x)
///
///  @returns The value of erf(x).
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> result = this->arg->evaluate();
            result.erf();
            return result;
        }

//------------------------------------------------------------------------------
///  @brief Reduce the erf(x).
///
///  @returns Reduced graph from erf.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            if (constant_cast(this->arg).get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto ap1 = piecewise_1D_cast(this->arg);
            if (ap1.get()) {
                return piecewise_1D(this->evaluate(),
                                    ap1->get_arg());
            }

            auto ap2 = piecewise_2D_cast(this->arg);
            if (ap2.get()) {
                return piecewise_2D(this->evaluate(),
                                    ap2->get_num_columns(),
                                    ap2->get_left(),
                                    ap2->get_right());
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d erf(y)/dx = 2/sqrt(pi)Exp(-y^2)*dy/dx
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = static_cast<T> (2)
                                     * std::numbers::inv_sqrtpi_v<T>
                                     * exp(this->arg*this->arg)*this->arg->df(x);
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto a = this->arg->compile(stream, registers,
                                            thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = erf";
                if constexpr (jit::use_cuda() && std::is_same<T, float>::value){
                    stream << "f";
                }
                stream << "("
                       << registers[a.get()] << ")";
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = erf_cast(x);
            if (x_cast.get()) {
                return this->arg->is_match(x_cast->get_arg());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "erf\\left(";
            this->arg->to_latex();
            std::cout << "\\right)";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return erf(this->arg->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"erf\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto a = this->arg->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[a.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Define erf convenience function.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Argument.
///  @returns A reduced exp node.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> erf(shared_leaf<T, SAFE_MATH> x) {
        auto temp = std::make_shared<erf_node<T, SAFE_MATH>> (x)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash();
             i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

///  Convenience type alias for shared erf nodes.
    template<std::floating_point T, bool SAFE_MATH=false>
    using shared_erf = std::shared_ptr<erf_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a erf node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_erf<T, SAFE_MATH> erf_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<erf_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Erfi node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief An imaginary error function node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  Note use templates here to defer this so it can use the operator functions.
//------------------------------------------------------------------------------
    template<jit::complex_scalar T, bool SAFE_MATH=false>
    class erfi_node final : public straight_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] a Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *a) {
            return "erfi" + jit::format_to_string(reinterpret_cast<size_t> (a));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a erfi node.
///
///  @param[in] x Argument.
//------------------------------------------------------------------------------
        erfi_node(shared_leaf<T, SAFE_MATH> x) :
        straight_node<T, SAFE_MATH> (x, erfi_node::to_string(x.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of erfi.
///
///  result = erfi(x)
///
///  @returns The value of erfi(x).
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> result = this->arg->evaluate();
            result.erfi();
            return result;
        }

//------------------------------------------------------------------------------
///  @brief Reduce the erfi(x).
///
///  @returns Reduced graph from erfi.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            if (constant_cast(this->arg).get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto ap1 = piecewise_1D_cast(this->arg);
            if (ap1.get()) {
                return piecewise_1D(this->evaluate(),
                                    ap1->get_arg());
            }

            auto ap2 = piecewise_2D_cast(this->arg);
            if (ap2.get()) {
                return piecewise_2D(this->evaluate(),
                                    ap2->get_num_columns(),
                                    ap2->get_left(),
                                    ap2->get_right());
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d erfi(z)/dx = 2/sqrt(pi)Exp(z^2)*dz/dx
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                T invsqpi;
                if constexpr(std::same_as<T, std::complex<float>>) {
                    invsqpi = std::numbers::inv_sqrtpi_v<float>;
                } else {
                    invsqpi = std::numbers::inv_sqrtpi_v<double>;
                }
                this->df_cache[hash] = static_cast<T> (2)
                                     * invsqpi
                                     * exp(this->arg*this->arg)*this->arg->df(x);
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto a = this->arg->compile(stream, registers,
                                            thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = special::erfi("
                       << registers[a.get()] << ")";
                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = erfi_cast(x);
            if (x_cast.get()) {
                return this->arg->is_match(x_cast->get_arg());
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "erfi\\left(";
            this->arg->to_latex();
            std::cout << "\\right)";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return erfi(this->arg->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"erfi\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto a = this->arg->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[a.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Define erfi convenience function.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Argument.
///  @returns A reduced exp node.
//------------------------------------------------------------------------------
    template<jit::complex_scalar T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> erfi(shared_leaf<T, SAFE_MATH> x) {
        auto temp = std::make_shared<erfi_node<T, SAFE_MATH>> (x)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash();
             i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

///  Convenience type alias for shared erfi nodes.
    template<jit::complex_scalar T, bool SAFE_MATH=false>
    using shared_erfi = std::shared_ptr<erfi_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a erfi node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<jit::complex_scalar T, bool SAFE_MATH=false>
    shared_erfi<T, SAFE_MATH> erfi_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<erfi_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  Hypot node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A hypot node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    class hypot_node final : public branch_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] l Argument node pointer.
///  @param[in] r Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *l,
                                     leaf_node<T, SAFE_MATH> *r) {
            return "hypot" + jit::format_to_string(reinterpret_cast<size_t> (l))
                           + jit::format_to_string(reinterpret_cast<size_t> (r));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a hypot node.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
        hypot_node(shared_leaf<T, SAFE_MATH> l,
                   shared_leaf<T, SAFE_MATH> r) :
        branch_node<T, SAFE_MATH> (l, r, hypot_node::to_string(l.get(),
                                                               r.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of hypot.
///
///  result = hypot(l, r)
///
///  @returns The value of hypot(l, r)
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> l_result = this->left->evaluate();
            backend::buffer<T> r_result = this->right->evaluate();
            return backend::hypot(l_result, r_result);
        }

//------------------------------------------------------------------------------
///  @brief Reduce a hypot node.
///
///  @returns A reduced hypot node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            auto lc = constant_cast(this->left);
            auto rc = constant_cast(this->right);

            if (rc.get() && rc->is(0)) {
                return sqrt(pow(this->left, static_cast<T> (2)));
            } else if (lc.get() && lc->is(0)) {
                return sqrt(pow(this->right, static_cast<T> (2)));
            } else if (rc.get() && lc.get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto pl1 = piecewise_1D_cast(this->left);
            auto pr1 = piecewise_1D_cast(this->right);
            if (pl1.get() && (rc.get() || pl1->is_arg_match(this->right))) {
                return piecewise_1D(this->evaluate(), pl1->get_arg());
            } else if (pr1.get() && (lc.get() || pr1->is_arg_match(this->left))) {
                return piecewise_1D(this->evaluate(), pr1->get_arg());
            }
            
            auto pl2 = piecewise_2D_cast(this->left);
            auto pr2 = piecewise_2D_cast(this->right);
            if (pl2.get() && (rc.get() || pl2->is_arg_match(this->right))) {
                return piecewise_2D(this->evaluate(),
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pr2.get() && (lc.get() || pr2->is_arg_match(this->left))) {
                return piecewise_2D(this->evaluate(),
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            }

//  Combine 2D and 1D piecewise constants if a row or column matches.
            if (pr2.get() && pr2->is_row_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.hypot_row(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pr2.get() && pr2->is_col_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.hypot_col(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pl2.get() && pl2->is_row_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.hypot_row(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pl2.get() && pl2->is_col_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.hypot_col(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            }

//  hypot(sqrt(a), sqrt(b)) -> sqrt(a + b)
//  hypot(a, sqrt(b)) -> sqrt(a^2 + b)
//  hypot(sqrt(a), b) -> sqrt(a + b^2)
            auto sql = sqrt_cast(this->left);
            auto sqr = sqrt_cast(this->right);
            if (sql.get() && sqr.get()) {
                return sqrt(sql->get_arg() + sqr->get_arg());
            } else if (sql.get()) {
                return sqrt(sql->get_arg() + pow(this->right,
                                                 static_cast<T> (2)));
            } else if (sqr.get()) {
                return sqrt(sqr->get_arg() + pow(this->left,
                                                 static_cast<T> (2)));
            }

//  hypoy(a,a) -> sqrt(2)sqrt(a^2)
            if (this->left->is_match(this->right)) {
                return std::numbers::sqrt2_v<T>*sqrt(pow(this->left,
                                                         static_cast<T> (2)));
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d hypot(a,b)/ dx = (a*da/dx + b*db/dx)/hypot(a,b)
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = (this->left*this->left->df(x) +
                                        this->right*this->right->df(x))
                                     / this->shared_from_this();
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto l = this->left->compile(stream, registers,
                                             thread_mem, usage);
                auto r = this->right->compile(stream, registers,
                                              thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = ";
                if constexpr (jit::use_metal<T> ()) {
                    stream << "length({";
                } else {
                    stream << "hypot";
                    if constexpr (jit::use_cuda() &&
                                  std::is_same<T, float>::value){
                        stream << "f";
                    }
                    stream << "(";
                }
                stream << registers[l.get()] << ", " << registers[r.get()];
                if constexpr (jit::use_metal<T> ()) {
                    stream << "})";
                } else {
                    stream << ")";
                }

                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = hypot_cast(x);
            if (x_cast.get()) {
//  Hypot is commutative.
                return (this->left->is_match(x_cast->get_left()) &&
                        this->right->is_match(x_cast->get_right())) ||
                       (this->right->is_match(x_cast->get_left()) &&
                        this->left->is_match(x_cast->get_right()));
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "hypot\\left(";
            this->left->to_latex();
            std::cout << ",";
            this->right->to_latex();
            std::cout << "\\right)";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return hypot(this->left->remove_pseudo(),
                             this->right->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"hypot\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto l = this->left->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[l.get()] << ";" << std::endl;
                auto r = this->right->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[r.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Build hypot node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced hypot node.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> hypot(shared_leaf<T, SAFE_MATH> l,
                                    shared_leaf<T, SAFE_MATH> r) {
        auto temp = std::make_shared<hypot_node<T, SAFE_MATH>> (l, r)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash(); i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

//------------------------------------------------------------------------------
///  @brief Build hypot node.
///
///  @tparam T         Base type of the calculation.
///  @tparam L         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced hypot node.
//------------------------------------------------------------------------------
    template<std::floating_point T, jit::float_scalar L, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> hypot(const L l,
                                    shared_leaf<T, SAFE_MATH> r) {
        return hypot(constant<T, SAFE_MATH> (static_cast<T> (l)), r);
    }

//------------------------------------------------------------------------------
///  @brief Build hypot node.
///
///  @tparam T         Base type of the calculation.
///  @tparam R         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced hypot node.
//------------------------------------------------------------------------------
    template<std::floating_point T, jit::float_scalar R, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> hypot(shared_leaf<T, SAFE_MATH> l,
                                    const R r) {
        return hypot(l, constant<T, SAFE_MATH> (static_cast<T> (r)));
    }

///  Convenience type alias for shared hypot nodes.
    template<std::floating_point T, bool SAFE_MATH=false>
    using shared_hypot = std::shared_ptr<hypot_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a hypot node.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_hypot<T, SAFE_MATH> hypot_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<hypot_node<T, SAFE_MATH>> (x);
    }

//******************************************************************************
//  copysign node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A copysign node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    class copysign_node final : public no_derivative<T, SAFE_MATH,
                                                     branch_node<T, SAFE_MATH>> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert node pointer to a string.
///
///  @param[in] l Argument node pointer.
///  @param[in] r Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *l,
                                     leaf_node<T, SAFE_MATH> *r) {
            return "copysign" + jit::format_to_string(reinterpret_cast<size_t> (l))
                              + jit::format_to_string(reinterpret_cast<size_t> (r));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a hypot node.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
//------------------------------------------------------------------------------
        copysign_node(shared_leaf<T, SAFE_MATH> l,
                      shared_leaf<T, SAFE_MATH> r) :
        no_derivative<T, SAFE_MATH,
                      branch_node<T, SAFE_MATH>> (l, r,
                                                  copysign_node::to_string(l.get(),
                                                                           r.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of copysign.
///
///  result = copysign(l, r)
///
///  @returns The value of copysign(l, r)
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> l_result = this->left->evaluate();
            backend::buffer<T> r_result = this->right->evaluate();
            return backend::copysign(l_result, r_result);
        }

//------------------------------------------------------------------------------
///  @brief Reduce a copysign node.
///
///  @returns A reduced copysign node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            auto lc = constant_cast(this->left);
            auto rc = constant_cast(this->right);

            if (rc.get() && rc->is(0)) {
                return sqrt(pow(this->left, static_cast<T> (2)));
            } else if (lc.get() && lc->is(0)) {
                return sqrt(pow(this->right, static_cast<T> (2)));
            } else if (rc.get() && lc.get()) {
                return constant<T, SAFE_MATH> (this->evaluate());
            }

            auto pl1 = piecewise_1D_cast(this->left);
            auto pr1 = piecewise_1D_cast(this->right);
            if (pl1.get() && (rc.get() || pl1->is_arg_match(this->right))) {
                return piecewise_1D(this->evaluate(), pl1->get_arg());
            } else if (pr1.get() && (lc.get() || pr1->is_arg_match(this->left))) {
                return piecewise_1D(this->evaluate(), pr1->get_arg());
            }
            
            auto pl2 = piecewise_2D_cast(this->left);
            auto pr2 = piecewise_2D_cast(this->right);
            if (pl2.get() && (rc.get() || pl2->is_arg_match(this->right))) {
                return piecewise_2D(this->evaluate(),
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pr2.get() && (lc.get() || pr2->is_arg_match(this->left))) {
                return piecewise_2D(this->evaluate(),
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            }

//  Combine 2D and 1D piecewise constants if a row or column matches.
            if (pr2.get() && pr2->is_row_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.copysign_row(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pr2.get() && pr2->is_col_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.copysign_col(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pl2.get() && pl2->is_row_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.copysign_row(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pl2.get() && pl2->is_col_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.copysign_col(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto l = this->left->compile(stream, registers,
                                             thread_mem, usage);
                auto r = this->right->compile(stream, registers,
                                              thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = copysign";
                if constexpr (jit::use_cuda() && std::is_same<T, float>::value){
                    stream << "f";
                }
                stream <<"("
                       << registers[l.get()] << ", "
                       << registers[r.get()] << ")";

                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = copysign_cast(x);
            if (x_cast.get()) {
                return (this->left->is_match(x_cast->get_left()) &&
                        this->right->is_match(x_cast->get_right()));
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "copysign\\left(";
            this->left->to_latex();
            std::cout << ",";
            this->right->to_latex();
            std::cout << "\\right)";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return copysign(this->left->remove_pseudo(),
                                this->right->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"copysign\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto l = this->left->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[l.get()] << ";" << std::endl;
                auto r = this->right->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[r.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Build copysign node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced copysign node.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> copysign(shared_leaf<T, SAFE_MATH> l,
                                       shared_leaf<T, SAFE_MATH> r) {
        auto temp = std::make_shared<copysign_node<T, SAFE_MATH>> (l, r)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash(); i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

//------------------------------------------------------------------------------
///  @brief Build copysign node.
///
///  @tparam T         Base type of the calculation.
///  @tparam L         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced copysign node.
//------------------------------------------------------------------------------
    template<std::floating_point T, jit::float_scalar L, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> copysign(const L l,
                                       shared_leaf<T, SAFE_MATH> r) {
        return copysign(constant<T, SAFE_MATH> (static_cast<T> (l)), r);
    }

//------------------------------------------------------------------------------
///  @brief Build power node.
///
///  @tparam T         Base type of the calculation.
///  @tparam R         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced copysign node.
//------------------------------------------------------------------------------
    template<std::floating_point T, jit::float_scalar R, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> copysign(shared_leaf<T, SAFE_MATH> l,
                                       const R r) {
        return copysign(l, constant<T, SAFE_MATH> (static_cast<T> (r)));
    }

///  Convenience type alias for shared copysign nodes.
    template<std::floating_point T, bool SAFE_MATH=false>
    using shared_copysign = std::shared_ptr<copysign_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a copysign node.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_copysign<T, SAFE_MATH> copysign_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<copysign_node<T, SAFE_MATH>> (x);
    }

//------------------------------------------------------------------------------
///  @brief Ln(x!) function to create constexpr for metal gpus.
///
///  @param[in] x The argument.
///  @returns Ln(x!)
//------------------------------------------------------------------------------
    constexpr float lfactorial(const size_t x) {
        float result{1};
        for (size_t i = 2; i <= x; i++) {
            result *= i;
        }
        return std::log<float> (result);
    }

//******************************************************************************
///  Cylindical Bessel function of the first kind node.
//******************************************************************************
//------------------------------------------------------------------------------
///  @brief A Cylindical bessel function of the first kind node.
///
///  Note use templates here to defer this so it can use the operator functions.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    class cyl_bessel_j_node final : public branch_node<T, SAFE_MATH> {
    private:
//------------------------------------------------------------------------------
///  @brief Convert the node pointer to a string.
///
///  @param[in] l Argument node pointer.
///  @param[in] r Argument node pointer.
///  @return A string rep of the node.
//------------------------------------------------------------------------------
        static std::string to_string(leaf_node<T, SAFE_MATH> *l,
                                     leaf_node<T, SAFE_MATH> *r) {
            return "cyl_bessel_j" + jit::format_to_string(reinterpret_cast<size_t> (l))
                                  + jit::format_to_string(reinterpret_cast<size_t> (r));
        }

    public:
//------------------------------------------------------------------------------
///  @brief Construct a Cylindical bessel function of the first kind node.
///
///  @param[in] nu  Bessel function order.
///  @param[in] arg Bessel function argument.
//------------------------------------------------------------------------------
        cyl_bessel_j_node(shared_leaf<T, SAFE_MATH> nu,
                          shared_leaf<T, SAFE_MATH> arg) :
        branch_node<T, SAFE_MATH> (nu, arg,
                                   cyl_bessel_j_node::to_string(nu.get(),
                                                                arg.get())) {}

//------------------------------------------------------------------------------
///  @brief Evaluate the results of cyl_bessel_j.
///
///  result = l^r
///
///  @returns The value of l^r.
//------------------------------------------------------------------------------
        virtual backend::buffer<T> evaluate() {
            backend::buffer<T> l_result = this->left->evaluate();
            backend::buffer<T> r_result = this->right->evaluate();
            return backend::cyl_bessel_j(l_result, r_result);
        }

//------------------------------------------------------------------------------
///  @brief Reduce a cyl_bessel_j node.
///
///  @returns A reduced cyl_bessel_j node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> reduce() {
            auto l = constant_cast(this->left);
            auto r = constant_cast(this->right);

            if (r.get() && l.get()) {
                if (r->is(0)) {
                    return constant<T, SAFE_MATH> (static_cast<T> (l->is(0)));
                } else {
                    return constant<T, SAFE_MATH> (this->evaluate());
                }
            }

            auto pl1 = piecewise_1D_cast(this->left);
            auto pr1 = piecewise_1D_cast(this->right);

            if (pl1.get() && (r.get() || pl1->is_arg_match(this->right))) {
                return piecewise_1D(this->evaluate(), pl1->get_arg());
            } else if (pr1.get() && (l.get() || pr1->is_arg_match(this->left))) {
                return piecewise_1D(this->evaluate(), pr1->get_arg());
            }

            auto pl2 = piecewise_2D_cast(this->left);
            auto pr2 = piecewise_2D_cast(this->right);

            if (pl2.get() && (r.get() || pl2->is_arg_match(this->right))) {
                return piecewise_2D(this->evaluate(),
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pr2.get() && (l.get() || pr2->is_arg_match(this->left))) {
                return piecewise_2D(this->evaluate(),
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            }

//  Combine 2D and 1D piecewise constants if a row or column matches.
            if (pr2.get() && pr2->is_row_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.multiply_row(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pr2.get() && pr2->is_col_match(this->left)) {
                backend::buffer<T> result = pl1->evaluate();
                result.multiply_col(pr2->evaluate());
                return piecewise_2D(result,
                                    pr2->get_num_columns(),
                                    pr2->get_left(),
                                    pr2->get_right());
            } else if (pl2.get() && pl2->is_row_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.multiply_row(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            } else if (pl2.get() && pl2->is_col_match(this->right)) {
                backend::buffer<T> result = pl2->evaluate();
                result.multiply_col(pr1->evaluate());
                return piecewise_2D(result,
                                    pl2->get_num_columns(),
                                    pl2->get_left(),
                                    pl2->get_right());
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Transform node to derivative.
///
///  d cyl_bessel_j(ν,x)/dx = (cyl_bessel_j(ν - 1,x) - cyl_bessel_j(ν + 1,x))/2
///
///  @param[in] x The variable to take the derivative to.
///  @returns The derivative of the node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> df(shared_leaf<T, SAFE_MATH> x) {
            if (this->is_match(x)) {
                return one<T, SAFE_MATH> ();
            }

            const size_t hash = reinterpret_cast<size_t> (x.get());
            if (this->df_cache.find(hash) == this->df_cache.end()) {
                this->df_cache[hash] = (cyl_bessel_j(this->left - 1.0, this->right) -
                                        cyl_bessel_j(this->left + 1.0, this->right))
                                     / 2.0*this->right->df(x);
            }
            return this->df_cache[hash];
        }

//------------------------------------------------------------------------------
///  @brief Compile preamble.
///
///  @param[in,out] stream          String buffer stream.
///  @param[in,out] registers       List of defined registers.
///  @param[in,out] visited         List of visited nodes.
///  @param[in,out] usage           List of register usage count.
///  @param[in,out] textures1d      List of 1D textures.
///  @param[in,out] textures2d      List of 2D textures.
///  @param[in,out] pre_funcs       Set of preamble functions.
///  @param[in,out] avail_const_mem Available constant memory.
//------------------------------------------------------------------------------
        virtual void compile_preamble(std::ostringstream &stream,
                                      jit::register_map &registers,
                                      jit::visiter_map &visited,
                                      jit::register_usage &usage,
                                      jit::texture1d_list &textures1d,
                                      jit::texture2d_list &textures2d,
                                      jit::preamble_map &pre_funcs,
                                      int &avail_const_mem) {
            if constexpr(jit::use_metal<T> ()) {
                if (!pre_funcs.contains("lgamma")) {
                    pre_funcs.insert("lgamma");

                    stream << "float lgamma_small(size_t x) {"                                        << std::endl
                           << "    float result = 0;"                                                 << std::endl
                           << "    do {"                                                              << std::endl
                           << "        result += log(static_cast<float> (--x));"                      << std::endl
                           << "    } while(x >= 3);"                                                  << std::endl
                           <<                                                                            std::endl
                           << "    return result;"                                                    << std::endl
                           << "}"                                                                     << std::endl
                           <<                                                                            std::endl
                           << "float lgamma_imp(const size_t x) {"                                    << std::endl
                           << "    constexpr float factorials[] = {"                                  << std::endl
                           << "        " << lfactorial(14) << ","                                     << std::endl
                           << "        " << lfactorial(15) << ","                                     << std::endl
                           << "        " << lfactorial(16) << ","                                     << std::endl
                           << "        " << lfactorial(17) << ","                                     << std::endl
                           << "        " << lfactorial(18) << ","                                     << std::endl
                           << "        " << lfactorial(19) << ","                                     << std::endl
                           << "        " << lfactorial(20) << ","                                     << std::endl
                           << "        " << lfactorial(21) << ","                                     << std::endl
                           << "        " << lfactorial(22) << ","                                     << std::endl
                           << "        " << lfactorial(23) << ","                                     << std::endl
                           << "        " << lfactorial(24) << ","                                     << std::endl
                           << "        " << lfactorial(25) << ","                                     << std::endl
                           << "        " << lfactorial(26) << ","                                     << std::endl
                           << "        " << lfactorial(27) << ","                                     << std::endl
                           << "        " << lfactorial(28) << ","                                     << std::endl
                           << "        " << lfactorial(29) << ","                                     << std::endl
                           << "        " << lfactorial(30) << ","                                     << std::endl
                           << "        " << lfactorial(31) << ","                                     << std::endl
                           << "        " << lfactorial(32)                                            << std::endl
                           << "    };"                                                                << std::endl
                           << "    return factorials[x];"                                             << std::endl
                           << "}"                                                                     << std::endl
                           <<                                                                            std::endl
                           << "float leval_rational(const size_t x) {"                                << std::endl
                           << "    const float z = 1.0f/x;"                                           << std::endl
                           << "    const float z2 = 1.0f/(x*x);"                                      << std::endl
                           << "    float4 t = float4(56906521.91347156388090791033559122686859*z2 + " << std::endl
                           << "                      86363131.28813859145546927288977868422342,"      << std::endl
                           << "                      103794043.1163445451906271053616070238554*z2 + " << std::endl
                           << "                      43338889.32467613834773723740590533316085,"      << std::endl
                           << "                      120543840, 39916800*z2 + 150917976);"            << std::endl
                           << "    t *= z2;"                                                          << std::endl
                           << "    t += float4(14605578.08768506808414169982791359218571,"            << std::endl
                           << "                3481712.15498064590882071018964774556468,"             << std::endl
                           << "                105258076, 45995730);"                                 << std::endl
                           << "    t *= z2;"                                                          << std::endl
                           << "    t += float4(601859.6171681098786670226533699352302507,"            << std::endl
                           << "                75999.29304014542649875303443598909137092,"            << std::endl
                           << "                13339535, 2637558);"                                   << std::endl
                           << "    t *= z2;"                                                          << std::endl
                           << "    t += float4(6955.999602515376140356310115515198987526f,"           << std::endl
                           << "                449.9445569063168119446858607650988409623f,"           << std::endl
                           << "                357423, 32670);"                                       << std::endl
                           << "    t *= z2;"                                                          << std::endl
                           << "    t += float4(19.51992788247617482847860966235652136208f,"           << std::endl
                           << "                0.5098416655656676188125178644804694509993f,"          << std::endl
                           << "                1925, 66);"                                            << std::endl
                           << "    t.xz *= z2;"                                                       << std::endl
                           << "    t.x += 0.006061842346248906525783753964555936883222f;"             << std::endl
                           << "    t.z += 1;"                                                         << std::endl
                           << "    t.yw *= z;"                                                        << std::endl
                           << "    return log((t.x + t.y)/(t.z + t.w));"                              << std::endl
                           << "}"                                                                     << std::endl
                           <<                                                                            std::endl
                           << "float lgamma(const size_t x) {"                                        << std::endl
                           << "    if (x < 3) {"                                                      << std::endl
                           << "        return 0;"                                                     << std::endl
                           << "    } else if (x < 15) {"                                              << std::endl
                           << "        return lgamma_small(x);"                                       << std::endl
                           << "    } else if (x < 34) {"                                              << std::endl
                           << "        return lgamma_imp(x - 15);"                                    << std::endl
                           << "    } else {"                                                          << std::endl
                           << "        const float zgh{x + 6.024680040776729583740234375f - 0.5f};"   << std::endl
                           << "        const float result = (log(zgh) - 1)*(x - 0.5f);"               << std::endl
                           << "        if (result*numeric_limits<float>::epsilon() < 20) {"           << std::endl
                           << "            return result + leval_rational(x);"                        << std::endl
                           << "        } else {"                                                      << std::endl
                           << "            return result;"                                            << std::endl
                           << "        }"                                                             << std::endl
                           << "    }"                                                                 << std::endl
                           << "}"                                                                     << std::endl;
                }
                if (!pre_funcs.contains("cyl_bessel_j")) {
                    pre_funcs.insert("cyl_bessel_j");

                    stream << "float cyl_bessel_ij_series(const size_t nu, const float x) {"                            << std::endl
                           << "    if (x == 0) {"                                                                       << std::endl
                           << "        return static_cast<float> (nu == 0);"                                            << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    const float x2 = x/2;"                                                               << std::endl
                           << "    const float fact = exp(nu*log(x2) - lgamma(nu + 1));"                                << std::endl
                           << "    const float x4 = -x2*x2;"                                                            << std::endl
                           << "    float term = x4/(nu + 1);"                                                           << std::endl
                           << "    float jn = 1 + term;"                                                                << std::endl
                           <<                                                                                              std::endl
                           << "    for (uint8_t i = 2; i < 200 && abs(term/jn) >= numeric_limits<float>::epsilon();"    << std::endl
                           << "         ++i) {"                                                                         << std::endl
                           << "        term *= x4/(i*(nu + i));"                                                        << std::endl
                           << "        jn += term;"                                                                     << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    return fact*jn;"                                                                     << std::endl
                           << "}"                                                                                       << std::endl
                           <<                                                                                              std::endl
                           << "float cyl_bessel_jn_asymp(const size_t nu, const float x) {"                             << std::endl
                           << "    const float eightx = 8*x;"                                                           << std::endl
                           << "    const float mu = 4*nu*nu;"                                                           << std::endl
                           <<                                                                                              std::endl
                           << "    float p{1};"                                                                         << std::endl
                           << "    float epsp{0};"                                                                      << std::endl
                           <<                                                                                              std::endl
                           << "    uint64_t k = 1;"                                                                     << std::endl
                           <<                                                                                              std::endl
                           << "    float term = (mu - 1)/eightx;"                                                       << std::endl
                           << "    float epsq = abs(term) < 0;"                                                         << std::endl
                           << "    float q = term;"                                                                     << std::endl
                           <<                                                                                              std::endl
                           << "    k++;"                                                                                << std::endl
                           <<                                                                                              std::endl
                           << "    while (k < 1000 && !(epsp && epsq && k > nu/static_cast<float> (2))) {"              << std::endl
                           << "        term *= -(mu - (2*k - 1)*(2*k - 1))/(k*eightx);"                                 << std::endl
                           << "        epsp = abs(term) < numeric_limits<float>::epsilon()*abs(p);"                     << std::endl
                           << "        p += term;"                                                                      << std::endl
                           <<                                                                                              std::endl
                           << "        k++;"                                                                            << std::endl
                           <<                                                                                              std::endl
                           << "        term *= (mu - (2*k - 1)*(2*k - 1))/(k*eightx);"                                  << std::endl
                           << "        epsq = abs(term) < numeric_limits<float>::epsilon()*abs(q);"                     << std::endl
                           << "        q += term;"                                                                      << std::endl
                           <<                                                                                              std::endl
                           << "        k++;"                                                                            << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    const float chi = x - (nu + static_cast<float> (0.5))*M_PI_2_F;"                     << std::endl
                           << "    const float coef = sqrt(M_2_PI_F/x);"                                                << std::endl
                           << "    float coschi;"                                                                       << std::endl
                           << "    const float sinchi = sincos(chi, coschi);"                                           << std::endl
                           << "    return coef*(coschi*p - sinchi*q);"                                                  << std::endl
                           << "}"                                                                                       << std::endl
                           <<                                                                                              std::endl
                           << "void bessel_jn_work(const uint16_t i, const float br, const float fp_min,"               << std::endl
                           << "                    thread float &a, thread float &bi, thread float &dr,"                << std::endl
                           << "                    thread float &di, thread float &cr, thread float &ci,"               << std::endl
                           << "                    thread float &dlr, thread float &dli, thread float &p,"              << std::endl
                           << "                    thread float &q) {"                                                  << std::endl
                           << "    a += 2*(i - 1);"                                                                     << std::endl
                           << "    bi += 2;"                                                                            << std::endl
                           << "    dr = a*dr + br;"                                                                     << std::endl
                           << "    di = a*di + bi;"                                                                     << std::endl
                           << "    if (abs(dr) + abs(di) < fp_min) {"                                                   << std::endl
                           << "        dr = fp_min;"                                                                    << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    const float fact2 = a/(cr*cr + ci*ci);"                                              << std::endl
                           << "    cr = br + cr*fact2;"                                                                 << std::endl
                           << "    ci = bi - ci*fact2;"                                                                 << std::endl
                           << "    if (abs(cr) + abs(ci) < fp_min) {"                                                   << std::endl
                           << "        cr = fp_min;"                                                                    << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    const float den = dr*dr + di*di;"                                                    << std::endl
                           << "    dr /= den;"                                                                          << std::endl
                           << "    di /= -den;"                                                                         << std::endl
                           << "    dlr = cr*dr - ci*di;"                                                                << std::endl
                           << "    dli = cr*di + ci*dr;"                                                                << std::endl
                           << "    const float temp = p*dlr - q*dli;"                                                   << std::endl
                           << "    q = p*dli + q*dlr;"                                                                  << std::endl
                           << "    p = temp;"                                                                           << std::endl
                           << "}"                                                                                       << std::endl
                           <<                                                                                              std::endl
                           << "size_t max(const size_t a, const float b) {"                                             << std::endl
                           << "    return a > b ? a : b;"                                                               << std::endl
                           << "}"                                                                                       << std::endl
                           <<                                                                                              std::endl
                           << "float bessel_jn(const size_t nu, const float x) {"                                       << std::endl
                           << "    if (x == 0) {"                                                                       << std::endl
                           << "        if (nu == 0) {"                                                                  << std::endl
                           << "            return 1;"                                                                   << std::endl
                           << "        } else {"                                                                        << std::endl
                           << "            return 0;"                                                                   << std::endl
                           << "        }"                                                                               << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    const float fp_min = sqrt(numeric_limits<float>::min());"                            << std::endl
                           << "    const float x_min{2};"                                                               << std::endl
                           <<                                                                                              std::endl
                           << "    const size_t nl = x < x_min ? static_cast<size_t> (nu + static_cast<float> (0.5))"   << std::endl
                           << "                                : max(static_cast<size_t> (0),"                          << std::endl
                           << "                                      nu - x + static_cast<float> (1.5));"               << std::endl
                           <<                                                                                              std::endl
                           << "    const float mu = nu - nl;"                                                           << std::endl
                           << "    const float mu2 = mu*mu;"                                                            << std::endl
                           << "    const float invx = 1/x;"                                                             << std::endl
                           << "    const float invx2 = 2*invx;"                                                         << std::endl
                           << "    const float w = M_2_PI_F*invx;"                                                      << std::endl
                           << "    float h = max(nu*invx, fp_min);"                                                     << std::endl
                           <<                                                                                              std::endl
                           << "    float b = invx2*nu + invx2;"                                                         << std::endl
                           << "    float d = b;"                                                                        << std::endl
                           << "    if (abs(d) < fp_min) {"                                                              << std::endl
                           << "        d = fp_min;"                                                                     << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    float c = b - 1/h;"                                                                  << std::endl
                           << "    if (abs(c) < fp_min) {"                                                              << std::endl
                           << "        c = fp_min;"                                                                     << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    d = 1/d;"                                                                            << std::endl
                           << "    float del = c*d;"                                                                    << std::endl
                           << "    h *= del;"                                                                           << std::endl
                           << "    int8_t isign = d < 0 ? -1 : 1;"                                                      << std::endl
                           <<                                                                                              std::endl
                           << "    for (uint16_t i = 2; i <= 15000 && abs(del - 1) > numeric_limits<float>::epsilon();" << std::endl
                           << "         ++i) {"                                                                         << std::endl
                           << "        b += invx2;"                                                                     << std::endl
                           << "        d = b - d;"                                                                      << std::endl
                           << "        if (abs(d) < fp_min) {"                                                          << std::endl
                           << "           d = fp_min;"                                                                  << std::endl
                           << "        }"                                                                               << std::endl
                           << "        c = b - 1/c;"                                                                    << std::endl
                           << "        if (abs(c) < fp_min) {"                                                          << std::endl
                           << "            c = fp_min;"                                                                 << std::endl
                           << "        }"                                                                               << std::endl
                           << "        d = 1/d;"                                                                        << std::endl
                           << "        del = c*d;"                                                                      << std::endl
                           << "        h *= del;"                                                                       << std::endl
                           << "        if (d < 0) {"                                                                    << std::endl
                           << "            isign = -isign;"                                                             << std::endl
                           << "        }"                                                                               << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    float jnul = isign*fp_min;"                                                          << std::endl
                           << "    float jpnul = h*jnul;"                                                               << std::endl
                           << "    const float jnul1 = jnul;"                                                           << std::endl
                           << "    float fact = nu*invx;"                                                               << std::endl
                           << "    for (size_t l = nl; l >= 1; --l) {"                                                  << std::endl
                           << "        const float jnutemp = fact*jnul + jpnul;"                                        << std::endl
                           << "        fact -= invx;"                                                                   << std::endl
                           << "        jpnul = fact*jnutemp - jnul;"                                                    << std::endl
                           << "        jnul = jnutemp;"                                                                 << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    if (jnul == 0) {"                                                                    << std::endl
                           << "        jnul = numeric_limits<float>::epsilon();"                                        << std::endl
                           << "    }"                                                                                   << std::endl
                           <<                                                                                              std::endl
                           << "    const float f = jpnul/jnul;"                                                         << std::endl
                           <<                                                                                              std::endl
                           << "    float a = static_cast<float> (0.25) - mu2;"                                          << std::endl
                           << "    float q{1};"                                                                         << std::endl
                           << "    float p = -invx/2;"                                                                  << std::endl
                           << "    const float br = 2*x;"                                                               << std::endl
                           << "    float bi{2};"                                                                        << std::endl
                           << "    float fact2 = a*invx/(p*p + q*q);"                                                   << std::endl
                           << "    float cr = br + q*fact2;"                                                            << std::endl
                           << "    float ci = bi + p*fact2;"                                                            << std::endl
                           << "    float den = br*br + bi*bi;"                                                          << std::endl
                           << "    float dr = br/den;"                                                                  << std::endl
                           << "    float di = -bi/den;"                                                                 << std::endl
                           << "    float dlr = cr*dr - ci*di;"                                                          << std::endl
                           << "    float dli = cr*di + ci*dr;"                                                          << std::endl
                           << "    float temp = p*dlr - q*dli;"                                                         << std::endl
                           << "    q = p*dli + q*dlr;"                                                                  << std::endl
                           << "    p = temp;"                                                                           << std::endl
                           <<                                                                                              std::endl
                           << "    bessel_jn_work(2, br, fp_min, a, bi, dr, di, cr, ci, dlr, dli, p, q);"               << std::endl
                           <<                                                                                              std::endl
                           << "    for (uint16_t i = 3;"                                                                << std::endl
                           << "         i <= 15000 && (abs(dlr - 1) + abs(dli)) >= numeric_limits<float>::epsilon();"   << std::endl
                           << "         ++i) {"                                                                         << std::endl
                           << "        bessel_jn_work(i, br, fp_min, a, bi, dr, di, cr, ci, dlr, dli, p, q);"           << std::endl
                           << "    }"                                                                                   << std::endl
                           << "    const float gam = (p - f)/q;"                                                        << std::endl
                           << "    const float jmu = sqrt(w/((p - f)*gam + q));"                                        << std::endl
                           <<                                                                                              std::endl
                           << "    return copysign(jmu, jnul)*jnul1/jnul;"                                              << std::endl
                           << "}"                                                                                       << std::endl
                           <<                                                                                              std::endl
                           << "float cyl_bessel_j(const size_t nu, const float x) {"                                    << std::endl
                           << "    if (isnan(x)) {"                                                                     << std::endl
                           << "        return numeric_limits<float>::quiet_NaN();"                                      << std::endl
                           << "    } else if (isinf(x)) {"                                                              << std::endl
                           << "        return 0;"                                                                       << std::endl
                           << "    } else if (x*x < 10*(nu + 1)) {"                                                     << std::endl
                           << "        return cyl_bessel_ij_series(nu, x);"                                             << std::endl
                           << "    } else if (x > 1000) {"                                                              << std::endl
                           << "        return cyl_bessel_jn_asymp(nu, x);"                                              << std::endl
                           << "    } else {"                                                                            << std::endl
                           << "        return bessel_jn(nu, x);"                                                        << std::endl
                           << "    }"                                                                                   << std::endl
                           << "}"                                                                                       << std::endl;
                }
            }
            if (!visited.contains(this)) {
                this->left->compile_preamble(stream, registers,
                                             visited, usage,
                                             textures1d, textures2d,
                                             pre_funcs, avail_const_mem);
                this->right->compile_preamble(stream, registers,
                                              visited, usage,
                                              textures1d, textures2d,
                                              pre_funcs, avail_const_mem);
                visited.insert(this);
#ifdef SHOW_USE_COUNT
                usage[this] = 1;
            } else {
                ++usage[this];
#endif
            }
        }

//------------------------------------------------------------------------------
///  @brief Compile the node.
///
///  @param[in,out] stream     String buffer stream.
///  @param[in,out] registers  List of defined registers.
///  @param[in]     thread_mem List of defined thread memory registers.
///  @param[in]     usage      List of register usage count.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH>
        compile(std::ostringstream &stream,
                jit::register_map &registers,
                const jit::register_map &thread_mem,
                const jit::register_usage &usage) {
            if (registers.find(this) == registers.end()) {
                auto l = this->left->compile(stream, registers,
                                             thread_mem, usage);
                auto r = this->right->compile(stream, registers,
                                              thread_mem, usage);

                registers[this] = jit::to_string('r', this);
                stream << "        const ";
                jit::add_type<T> (stream);
                stream << " " << registers[this] << " = ";
                if constexpr (jit::use_cuda()) {
                    stream << "jn";
                    if constexpr (std::same_as<T, float>) {
                        stream << "f";
                    }
                } else {

#ifndef HAS_STD_BESSEL
                    if (!jit::use_metal<T> ()) {
                        stream << "special::";
                    }
#endif
                    stream << "cyl_bessel_j";
                }

                stream << "("
                       << registers[l.get()] << ", "
                       << registers[r.get()] << ")";

                this->endline(stream, usage);
            }

            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Query if the nodes match.
///
///  @param[in] x Other graph to check if it is a match.
///  @returns True if the nodes are a match.
//------------------------------------------------------------------------------
        virtual bool is_match(shared_leaf<T, SAFE_MATH> x) {
            if (this == x.get()) {
                return true;
            }

            auto x_cast = cyl_bessel_j_cast(x);
            if (x_cast.get()) {
                return (this->left->is_match(x_cast->get_left()) &&
                        this->right->is_match(x_cast->get_right()));
            }

            return false;
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to latex.
//------------------------------------------------------------------------------
        virtual void to_latex() const {
            std::cout << "cyl_bessel_j\\left(";
            this->left->to_latex();
            std::cout << ",";
            this->right->to_latex();
            std::cout << "\\right)";
        }

//------------------------------------------------------------------------------
///  @brief Remove pseudo variable nodes.
///
///  @returns A tree without variable nodes.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> remove_pseudo() {
            if (this->has_pseudo()) {
                return cyl_bessel_j(this->left->remove_pseudo(),
                                    this->right->remove_pseudo());
            }
            return this->shared_from_this();
        }

//------------------------------------------------------------------------------
///  @brief Convert the node to vizgraph.
///
///  @param[in,out] stream    String buffer stream.
///  @param[in,out] registers List of defined registers.
///  @returns The current node.
//------------------------------------------------------------------------------
        virtual shared_leaf<T, SAFE_MATH> to_vizgraph(std::stringstream &stream,
                                                      jit::register_map &registers) {
            if (registers.find(this) == registers.end()) {
                const std::string name = jit::to_string('r', this);
                registers[this] = name;
                stream << "    " << name
                       << " [label = \"cyl_bessel_j\", shape = oval, style = filled, fillcolor = blue, fontcolor = white];" << std::endl;

                auto l = this->left->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[l.get()] << ";" << std::endl;
                auto r = this->right->to_vizgraph(stream, registers);
                stream << "    " << name << " -- " << registers[r.get()] << ";" << std::endl;
            }

            return this->shared_from_this();
        }
    };

//------------------------------------------------------------------------------
///  @brief Build cyl_bessel_j node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced cyl_bessel_j node.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> cyl_bessel_j(shared_leaf<T, SAFE_MATH> l,
                                           shared_leaf<T, SAFE_MATH> r) {
        auto temp = std::make_shared<cyl_bessel_j_node<T, SAFE_MATH>> (l, r)->reduce();
//  Test for hash collisions.
        for (size_t i = temp->get_hash(); i < std::numeric_limits<size_t>::max(); i++) {
            if (leaf_node<T, SAFE_MATH>::caches.nodes.find(i) ==
                leaf_node<T, SAFE_MATH>::caches.nodes.end()) {
                leaf_node<T, SAFE_MATH>::caches.nodes[i] = temp;
                return temp;
            } else if (temp->is_match(leaf_node<T, SAFE_MATH>::caches.nodes[i])) {
                return leaf_node<T, SAFE_MATH>::caches.nodes[i];
            }
        }
#if defined(__clang__) || defined(__GNUC__)
        __builtin_unreachable();
#else
        assert(false && "Should never reach.");
#endif
    }

//------------------------------------------------------------------------------
///  @brief Build cyl_bessel_j node.
///
///  @tparam T         Base type of the calculation.
///  @tparam SAFE_MATH Use @ref general_concepts_safe_math operations.
///
///  @param[in] l Left branch.
///  @param[in] r Right branch.
///  @returns A reduced cyl_bessel_j node.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_leaf<T, SAFE_MATH> cyl_bessel_j(const size_t l,
                                           shared_leaf<T, SAFE_MATH> r) {
        return cyl_bessel_j(constant<T, SAFE_MATH> (static_cast<T> (l)), r);
    }

///  Convenience type alias for shared cyl_bessel_j nodes.
    template<std::floating_point T, bool SAFE_MATH=false>
    using shared_cyl_bessel_j = std::shared_ptr<cyl_bessel_j_node<T, SAFE_MATH>>;

//------------------------------------------------------------------------------
///  @brief Cast to a cyl_bessel_j node.
///
///  @param[in] x Leaf node to attempt cast.
///  @returns An attempted dynamic cast.
//------------------------------------------------------------------------------
    template<std::floating_point T, bool SAFE_MATH=false>
    shared_cyl_bessel_j<T, SAFE_MATH> cyl_bessel_j_cast(shared_leaf<T, SAFE_MATH> x) {
        return std::dynamic_pointer_cast<cyl_bessel_j_node<T, SAFE_MATH>> (x);
    }
}

#endif /* math_h */
