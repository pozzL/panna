#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace panna {

    template <typename Hasher>
    class GeometricGuess {
    private:
        float R;
        float c;
        float w;
        float p1;
        float p2;
        size_t K;
        size_t L;

    public:
        GeometricGuess( float R, float w, size_t n, float c, float delta, 
                       const Hasher& hasher ): 
            R( R ), c( c ), w( w ) {
            p1 = hasher.collision_probability( R );
            p2 = hasher.collision_probability( c * R );

            if ( p2 <= 0.0f || p2 >= 1.0f || p1 <= p2 || p1 >= 1.0f ) {
                throw std::invalid_argument( "Not valid probabilities" );
            }

            // K = ceil( ln(n) / ln(1 / p2) )
            double k_real = std::log( static_cast<double>( n ) ) / 
                            std::log( 1.0 / p2 );
            K = std::ceil( k_real );

            // L = ceil( ln(delta) / ln(1 - p1^K) )
            double p1_k = std::pow( static_cast<double>( p1 ), 
                                    static_cast<double>( K ) );
            double l_real = std::log( static_cast<double>( delta ) ) / std::log1p( -p1_k );
            L = std::ceil( l_real );
        }

        float get_R() const { return R; }
        float get_c() const { return c; }
        float get_w() const { return w; }
        float get_p1() const { return p1; }
        float get_p2() const { return p2; }
        size_t get_K() const { return K; }
        size_t get_L() const { return L; }
    };

} // namespace panna
