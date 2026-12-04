//implementatin of crNN (geometric guesses) by pozzL
#include <highfive/H5Easy.hpp>
#include <chrono>
#include <filesystem>

#include "panna/data.hpp"
#include "panna/distance.hpp"
#include "panna/lsh/euclidean.hpp"
#include "panna/rand.hpp"
#include "panna/trieindex.hpp"
#include "panna/geometric_guesses.hpp"


constexpr float c = 2;
constexpr float R = 600;
constexpr uint8_t attempts = 4;
constexpr float delta = 0.2f;
constexpr float alpha = 4;
constexpr uint8_t kNN = 5;

float compute_recall( const std::vector<std::pair<float, uint32_t>>& ground,
                      const std::vector<std::pair<float, uint32_t>>& actual ) {
    size_t k = actual.size();
    if ( k == 0 ) {
        return 0.0f;
    }
    float thresh = ground[k - 1].first;

    float cnt = 0.0;
    for ( auto pair : actual ) {
        if ( pair.first <= thresh ) {
            cnt += 1.0;
        }
    }

    return cnt / k;
}

template <uint8_t K, typename Guess>
void k_fixer( const std::vector<std::vector<float>>& data,
              const std::vector<std::vector<float>>& queries,
              const std::vector<Guess>& guesses,
              size_t dimensions ) {


    using Distance = panna::EuclideanDistance;
    using Dataset = panna::EuclideanPoints;
    using HasherBuilder = panna::E2LSHBuilder<K, Dataset, Distance>;
    using Hasher = HasherBuilder::Output;
    using IndexType = panna::Index<Dataset, Hasher, Distance>;

    std::vector<HasherBuilder> hbuilders;
    hbuilders.reserve( guesses.size() );
    for ( const auto& g : guesses ) {
        hbuilders.emplace_back( g.get_w(), dimensions );
    }

    std::vector<IndexType> indices;
    indices.reserve( guesses.size() );
    for ( size_t i = 0; i < guesses.size(); i++ ) {
        indices.emplace_back( dimensions, hbuilders.at(i), guesses[i].get_L() );
        for ( const auto& p : data ) {
            indices.at(i).insert( p.begin(), p.end() );
        }
        indices[i].rebuild();
        std::cerr << "index " << i << " ready (R=" << guesses[i].get_R()
                  << ", w=" << guesses[i].get_w()
                  << ", K=" << guesses[i].get_K()
                  << ", L=" << guesses[i].get_L() << ")" << std::endl;
    }
    
    std::vector<std::vector<std::pair<float, uint32_t>>> res; //100% correct
    std::vector<std::vector<std::pair<float, uint32_t>>> res_prob; //probabilistic k-NN
    
    res.resize( queries.size() );
    res_prob.resize( queries.size() );

    std::cout << "compute ground truth" << std::endl;

    size_t q_idx = 0;
    for ( const auto& q : queries ) {
    indices.at(0).search_brute_force( q.begin(), q.end(), kNN, res.at(q_idx) );
        q_idx++;
    }

    std::cout << "run queries" << std::endl;
    q_idx = 0;
    auto start = std::chrono::steady_clock::now();
    for ( const auto& q : queries ) {
        size_t i = 0;
        while ( res_prob.at(q_idx).size() < kNN && i < indices.size() ) {
            std::cout << "searching at index " << i << " by geometric guess for the query -> " << q_idx << std::endl;
            indices.at(i).search_geometric_guess( q.begin(), q.end(), kNN, guesses.at(i).get_R(),
                                                  res_prob.at(q_idx) );
            std::cout << "index -> " << i << " done, found -> "
                      << res_prob.at(q_idx).size() << " NN" << std::endl;
            i++;
        }
        q_idx++;
    }
    auto end = std::chrono::steady_clock::now();
    double elapsed_s =
        std::chrono::duration_cast<std::chrono::microseconds>( end - start ).count() /
        ( 1000.0 * 1000.0 );
    double qps = res.size() / elapsed_s;
    float avg_recall = 0.0;
    for ( size_t q_idx = 0; q_idx < res.size(); q_idx++ ) {
        float rec = compute_recall( res.at( q_idx ), res_prob.at( q_idx ) );
        avg_recall += rec;
    }
    avg_recall /= res.size();
    std::cout << res.size() << " queries " << "qps: " << qps << " average rcall " << avg_recall
              << " expected recall " << 1 - delta
              << " total number of collisions: " << panna::g_collisions
              << std::endl;
}

int main(int, char** ) {
    using Distance = panna::EuclideanDistance;
    using Dataset = panna::EuclideanPoints;
    using dummyHasher = panna::E2LSH<1,Dataset,Distance>;        
    using GeometricGuess = panna::GeometricGuess<dummyHasher>;

    H5Easy::File file( "fashion-mnist-784-euclidean.hdf5", 
                      H5Easy::File::ReadOnly );
    

    std::vector<std::vector<float>> data =
        H5Easy::load<std::vector<std::vector<float>>>( file, "/train" );

    std::vector<std::vector<float>> queries = 
        H5Easy::load<std::vector<std::vector<float>>>( file, "/test" );


    queries.resize( 1000 ); 

    std::cout << "data loaded" << std::endl;

    size_t dimensions = data[0].size();

    std::vector<GeometricGuess> guesses;
    guesses.reserve( attempts );

    float currR = R;
    //1. creating all geometric guesses with the dummyHasher just to calculate p1 and p2
    for ( size_t i = 0; i < attempts; i++ ) {
        float currW = alpha * currR;
        guesses.emplace_back( currR, currW, data.size(), c, delta,
                              dummyHasher( currW, dimensions, 0 ) );
        currR *= c;
    } 

    //becouse k and L will be always the same with w = alpha*R
    
    switch (guesses[0].get_K()) {
        case 1:  k_fixer<1>( data, queries, guesses, dimensions );  break;
        case 2:  k_fixer<2>( data, queries, guesses, dimensions );  break;
        case 3:  k_fixer<3>( data, queries, guesses, dimensions );  break;
        case 4:  k_fixer<4>( data, queries, guesses, dimensions );  break;
        case 5:  k_fixer<5>( data, queries, guesses, dimensions );  break;
        case 6:  k_fixer<6>( data, queries, guesses, dimensions );  break;
        case 7:  k_fixer<7>( data, queries, guesses, dimensions );  break;
        case 8:  k_fixer<8>( data, queries, guesses, dimensions );  break;
        case 9:  k_fixer<9>( data, queries, guesses, dimensions );  break;
        case 10: k_fixer<10>( data, queries, guesses, dimensions ); break;
        case 11: k_fixer<11>( data, queries, guesses, dimensions ); break;
        case 12: k_fixer<12>( data, queries, guesses, dimensions ); break;
        case 13: k_fixer<13>( data, queries, guesses, dimensions ); break;
        case 14: k_fixer<14>( data, queries, guesses, dimensions ); break;
        case 15: k_fixer<15>( data, queries, guesses, dimensions ); break;
        case 16: k_fixer<16>( data, queries, guesses, dimensions ); break;
        case 17: k_fixer<17>( data, queries, guesses, dimensions ); break;
        case 18: k_fixer<18>( data, queries, guesses, dimensions ); break;
        case 19: k_fixer<19>( data, queries, guesses, dimensions ); break;
        case 20: k_fixer<20>( data, queries, guesses, dimensions ); break;
        case 21: k_fixer<21>( data, queries, guesses, dimensions ); break;
        case 22: k_fixer<22>( data, queries, guesses, dimensions ); break;
        case 23: k_fixer<23>( data, queries, guesses, dimensions ); break;
        case 24: k_fixer<24>( data, queries, guesses, dimensions ); break;
        case 25: k_fixer<25>( data, queries, guesses, dimensions ); break;
        case 26: k_fixer<26>( data, queries, guesses, dimensions ); break;
        case 27: k_fixer<27>( data, queries, guesses, dimensions ); break;
        case 28: k_fixer<28>( data, queries, guesses, dimensions ); break;
        case 29: k_fixer<29>( data, queries, guesses, dimensions ); break;
        case 30: k_fixer<30>( data, queries, guesses, dimensions ); break;
        case 31: k_fixer<31>( data, queries, guesses, dimensions ); break;
        case 32: k_fixer<32>( data, queries, guesses, dimensions ); break;
        default:
            throw std::runtime_error( "Unsupported K: " + std::to_string( guesses[0].get_K() ) );
    }

     
}
