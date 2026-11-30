//implementatin of crNN by pozzL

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
constexpr float R = 0.2;
constexpr uint8_t attempts = 16;
constexpr float delta = 0.2f;
constexpr float alpha = 4;
constexpr uint8_t kNN = 5;

float compute_recall( const std::vector<std::pair<float, uint32_t>>& ground,
                      const std::vector<std::pair<float, uint32_t>>& actual ) {
    size_t k = actual.size();
    float thresh = ground[k - 1].first;

    float cnt = 0.0;
    for ( auto pair : actual ) {
        if ( pair.first <= thresh ) {
            cnt += 1.0;
        }
    }

    return cnt / k;
}

//dispather to use later
template <uint8_t K>
void k_fixer() {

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
    
    
    //1. creating all geometric guesses with the dummyHasher just to calculate p1 and p2
    for(size_t i = 1; i < attempts ; i++) {
        guesses[i] = GeometricGuess(R *i*2, alpha*(R*i*2), data.size(), c, delta, 
                                    dummyHasher( alpha*(R*i),dimensions,0 ) ); //to fix cant use [i]
    } 

    

    //2. create a list of Indexes, everyone with their HasherBuilder already with w and d to skip fit (uses dispatcher)

    
   //3. query and everything until kNN  
     
}
